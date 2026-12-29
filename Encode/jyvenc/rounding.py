"""Round every stored value only as finely as the picture needs, for smaller files.

A 16- or 32-bit float keeps far more digits than most blobs need, and those extra
digits are noise that doesn't compress. Here the blobs are drawn at every frame (and
halfway between frames, for slow motion) to measure how much each single value
changes the picture. Each value is then rounded to a power-of-two step chosen so
that every value adds about the same tiny error, and all of them together stay at a
wanted level. A small faint blob's colour ends up with few digits, the position of a
big one with many.

The file format doesn't change: the values are ordinary floats that end in zeros, so
every player reads the file as before.
"""

import math

import torch

from . import io as SIO
from . import model as M
from . import render as R

PROBES = 4                 # random probes per drawn batch; more = steadier estimate, slower
MIN_DRAWS = 64             # at least this many instants x probes in all (short clips, stills)
BATCH = 4                  # most instants drawn together (far apart in time)

# file columns (see io.py)
F_T0, F_LOG_ST, F_WEIGHT = 2, 3, 22
F_LOG_S = slice(10, 12)
# Coarsest step allowed, whatever the measurement says: it can't see the hard edge of a
# blob moving off a spot that nothing else covers. Positions are in blob sizes (sigma);
# rates are limited by what they add up to by the time the blob has faded out.
MAX_POS = 0.5
MAX_STEP = {F_LOG_ST: 0.25, 10: 0.25, 11: 0.25, 14: 0.25, 16: 0.5, 17: 0.5, 18: 0.5}
MAX_DRIFT = {12: 0.25, 13: 0.25, 15: 0.25, 19: 0.5, 20: 0.5, 21: 0.5}
END_STEP = 0.25            # start and end times, in blob lifetimes (sigma)
FINEST = 0.02              # don't refine a blob's steps further than this factor
LOCAL = 16.0               # a blob's own area may differ this many times more than the average
MAX_GROUP_STEP = {M.G_ROT: 0.05}


def with_midpoints(times):
    """The instants to measure at: every frame time and halfway to the next one."""
    out = []
    for k, t in enumerate(times):
        out.append(float(t))
        if k + 1 < len(times):
            out.append(0.5 * (float(t) + float(times[k + 1])))
    return out


def frame_times(duration, fps):
    """Frame times of a file, from its header."""
    if duration <= 0 or fps <= 0:
        return [0.0]
    return [i / fps for i in range(max(1, int(round(duration * fps))))]


def _file_rows(rows, bounds):
    return SIO.to_file_rows(rows.detach().cpu().float(), bounds.detach().cpu().float())


@torch.enable_grad()
def measure(rows, bounds, times, width, height, period=0.0, parent=None, groups=None, max_window=256, batch=BATCH):
    """How strongly each stored value acts on the picture.

    Returns (per blob value (N, 24), per group value (G, 9)): the mean squared change
    of the picture, averaged over `times`, per unit change squared of that value.
    Uses random probes: the squared gradient of (random signs x picture) has exactly
    that as its average.
    """
    device = rows.device
    f = _file_rows(rows, bounds).to(device)
    bounds = bounds.detach()
    if groups is None:
        groups = torch.zeros(0, M.GD, device=device)
    groups = groups.detach()
    acc = torch.zeros_like(f)
    gacc = torch.zeros_like(groups)
    gen = torch.Generator().manual_seed(1)
    nb = math.ceil(len(times) / batch)
    probes = max(PROBES, math.ceil(MIN_DRAWS / max(1, len(times))))
    for k in range(nb):
        ts = torch.tensor(times[k::nb], dtype=torch.float32, device=device)
        for _ in range(probes):
            leaf = f.clone().requires_grad_(True)
            gleaf = groups.clone().requires_grad_(True)
            r, _ = SIO.from_file_rows(leaf)
            sl, which = M.slice_frames(r, bounds, ts, period=period, parent=parent, groups=gleaf)
            if which.numel() == 0:
                break
            img, _ = R.render_frames(sl, which, len(ts), width, height, max_window=max_window)
            sign = torch.randint(0, 2, img.shape, generator=gen).to(img) * 2 - 1
            ((sign * img).sum() / math.sqrt(img[0].numel())).backward()
            acc += torch.nan_to_num(leaf.grad) ** 2
            if gleaf.grad is not None:
                gacc += torch.nan_to_num(gleaf.grad) ** 2
    scale = 1.0 / (probes * max(1, len(times)))
    return acc * scale, gacc * scale


def _pow2(step):
    return 2.0 ** torch.round(torch.log2(step))


def _snap(v, step):
    return torch.round(v / step) * step


def round_times(f, fine, cuts=None, gap=0.0):
    """Shorten start and end times that only mark where a blob has faded out (3 sigma
    from its peak), always outwards so nothing goes uncovered. Real cuts, and starts
    with a fade-in, stay exact, and no time moves across a cut.

    cuts: the only times that count as cuts, if they are known (None = every hard
    start and end does). Other hard ends then lie halfway between two frames, gap
    seconds apart, with nothing taking over there, so they may move within that gap."""
    f = f.clone()
    t0, st = f[:, F_T0], f[:, F_LOG_ST].exp()
    tol = 0.02 * st + 2e-4
    soft_lo = ((f[:, 0] - (t0 - 3 * st)).abs() < tol) & (f[:, 23] <= 0)
    soft_hi = (f[:, 1] - (t0 + 3 * st)).abs() < tol

    def crosses(old, new, cuts):
        """Is there a cut between old and new (or exactly at either)?"""
        if cuts.numel() == 0:
            return torch.zeros_like(old, dtype=torch.bool)
        a, b = torch.minimum(old, new) - 1e-4, torch.maximum(old, new) + 1e-4
        return torch.searchsorted(cuts, a) != torch.searchsorted(cuts, b, right=True)

    loose = torch.zeros_like(soft_hi)
    if cuts is None:
        cuts = torch.unique(torch.cat([f[:, 0][~soft_lo], f[:, 1][~soft_hi]]))
    else:
        cuts = torch.unique(torch.tensor(cuts, dtype=f.dtype, device=f.device))
        if gap > 0:
            loose = ~soft_hi & ((f[:, 1, None] - cuts[None]).abs() > 1e-3).all(1)
    ticks = _pow2((st * END_STEP * fine * SIO.TICKS).clamp(1, 4096))
    lo = torch.floor(f[:, 0] * SIO.TICKS / ticks) * ticks / SIO.TICKS
    ok = soft_lo & ~crosses(f[:, 0], lo, cuts)
    f[:, 0] = torch.where(ok, lo, f[:, 0])
    start = torch.round(f[:, 0].clamp(min=-10.0).double() * SIO.TICKS) / SIO.TICKS     # as the file stores it
    step = _pow2((st * END_STEP * fine).clamp(1e-4, 0.5)).double()
    hi = (start + torch.ceil((f[:, 1].double() - start) / step) * step).float()
    ok = soft_hi & ~crosses(f[:, 1], hi, cuts) & (hi > f[:, 0])
    f[:, 1] = torch.where(ok, hi, f[:, 1])
    if bool(loose.any()):
        coarse = 2.0 ** math.floor(math.log2(0.9 * gap))        # moves an end by under half the gap
        hi = (start + torch.round((f[:, 1].double() - start) / coarse) * coarse).float()
        f[:, 1] = torch.where(loose & (hi > f[:, 0]), hi, f[:, 1])
    return f


def round_values(rows, bounds, groups, sens, gsens, error_db, fine=None, timed=True, cuts=None, gap=0.0, bits=None):
    """Round blobs and group tracks so all the rounding together stays about
    error_db (PSNR) away from the unrounded picture. fine: per-blob factor (N,) on the
    step sizes, 1 = as measured, smaller = finer. bits: colour bits per blob; colours stored as codes (under 16 bits) are
    left as they are. Returns (rows, bounds, groups)."""
    device = rows.device
    f = _file_rows(rows, bounds)
    sens, gsens, g = sens.cpu(), gsens.cpu(), groups.detach().cpu().float().clone()
    coded = None if bits is None else bits.cpu() < 16
    if coded is not None:
        sens = sens.clone()
        sens[coded, 16:22] = 0.0
    used = int((sens > 0).sum()) + int((gsens > 0).sum())
    share = 10.0 ** (-error_db / 10.0) / max(1, used)             # squared error each value may add
    fine = torch.ones(f.shape[0]) if fine is None else fine.detach().cpu().float()
    if timed:
        f = round_times(f, fine, cuts, gap)
    out = f.clone()
    start = torch.round(f[:, 0].clamp(min=-10.0).double() * SIO.TICKS) / SIO.TICKS
    small = f[:, F_LOG_S].amin(1).exp()
    reach = (3 * f[:, F_LOG_ST].exp()).clamp(1e-3, 1e3)           # longest time from its peak it still shows
    if timed:
        reach = torch.minimum(reach, torch.maximum(f[:, 1] - f[:, F_T0], f[:, F_T0] - f[:, 0]).clamp_min(1e-3))
    for c in range(2, 23):
        step = torch.sqrt(12 * share / sens[:, c].clamp_min(1e-20)).clamp(1e-7, MAX_STEP.get(c, 1e3))
        if c == F_T0:
            step = _pow2(torch.minimum(step, 0.5 * f[:, F_LOG_ST].exp()) * fine).double()
            out[:, c] = (start + _snap(f[:, c].double() - start, step)).float()
            continue
        if c in (4, 5):
            step = torch.minimum(step, MAX_POS * small)
        elif c in (6, 7):
            step = torch.minimum(step, MAX_POS * small / reach)
        elif c in (8, 9):
            step = torch.minimum(step, 2 * MAX_POS * small / reach ** 2)
        elif c in MAX_DRIFT:
            step = torch.minimum(step, MAX_DRIFT[c] / reach)
        elif c == F_WEIGHT:
            step = torch.minimum(step, 0.5 * f[:, c] + 1e-6)
        out[:, c] = _snap(f[:, c], _pow2(step * fine))
    if coded is not None:
        out[coded, 16:22] = f[coded, 16:22]
    for c in range(1, M.GD):                                      # c 0 is the reference time: kept exact
        if g.shape[0]:
            step = torch.sqrt(12 * share / gsens[:, c].clamp_min(1e-20)).clamp(1e-7, MAX_GROUP_STEP.get(c, 1e-2))
            g[:, c] = _snap(g[:, c], _pow2(step))
    new_rows, new_bounds = SIO.from_file_rows(out)
    return new_rows.to(device), new_bounds.to(device), g.to(device)


@torch.enable_grad()
def compare(old, new, times, width, height, period=0.0, parent=None, max_window=256, batch=BATCH):
    """Draw the unrounded and rounded blobs, each (rows, bounds, groups). Returns the
    mean squared difference and, per blob, the mean difference in the area it decides."""
    device = old[0].device
    n = old[0].shape[0]
    total, blame, area = 0.0, torch.zeros(n, device=device), torch.zeros(n, device=device)
    nb = math.ceil(len(times) / batch)
    for k in range(nb):
        ts = torch.tensor(times[k::nb], dtype=torch.float32, device=device)
        drawn = []
        for rows, bounds, groups in (old, new):
            seen = M.shown(rows, bounds, ts, period)[1]
            sl, which = M.slice_frames(rows, bounds, ts, period=period, parent=parent, groups=groups)
            sl = {key: v.detach() for key, v in sl.items()}
            sl["color"].requires_grad_(True)
            img, _ = R.render_frames(sl, which, len(ts), width, height, max_window=max_window)
            drawn.append((sl["color"], img, seen))
        err = ((drawn[0][1] - drawn[1][1]) ** 2).mean(-1, keepdim=True).detach()
        total += float(err.sum()) / (height * width)
        # the gradient on a blob's colour adds up (its share of a pixel) x (what is fed in)
        for colour, img, seen in drawn:
            if not img.requires_grad or colour.shape[0] == 0:
                continue
            feed = torch.cat([err, torch.ones_like(err), torch.zeros_like(err)], -1)
            g, = torch.autograd.grad((img * feed).sum(), colour)
            blame.index_add_(0, seen, g[:, 0])
            area.index_add_(0, seen, g[:, 1])
    return total / max(1, len(times)), blame / area.clamp_min(1e-9)


def round_blobs(rows, bounds, times, width, height, error_db, period=0.0, parent=None, groups=None,
                max_window=256, batch=BATCH, passes=6, log=None, cuts=None, bits=None, sens=None):
    """Round everything so the picture stays about error_db (PSNR) from the unrounded
    one, with no blob's own area much worse than that.

    times: the clip's frame times. cuts: the times no blob may reach across, if they
    are known (see round_times). bits: each blob's colour bits, if not all 16 (see
    colour_bits.py; colours under 16 bits should already be snapped). sens: measure()'s
    result, if there already is one. Returns (rows, bounds, groups, PSNR against the
    unrounded picture)."""
    rows, bounds = rows.detach(), bounds.detach()
    groups = torch.zeros(0, M.GD, device=rows.device) if groups is None else groups.detach()
    if rows.shape[0] == 0:
        return rows, bounds, groups, 99.0
    gap = min((b - a for a, b in zip(times, times[1:])), default=0.0)
    times = with_midpoints(times)
    batch = max(1, min(BATCH, batch))
    if log and sens is None:
        log(f"[round] measuring how finely each value has to be stored ({rows.shape[0]} blobs, {len(times)} instants)")
    sens, gsens = sens or measure(rows, bounds, times, width, height, period, parent, groups, max_window, batch)
    limit = 10.0 ** (-error_db / 10.0)
    fine = torch.ones(rows.shape[0], device=rows.device)
    best, last = None, None
    for _ in range(passes):
        new = round_values(rows, bounds, groups, sens, gsens, error_db, fine, timed=not period > 0,
                           cuts=cuts, gap=gap, bits=bits)
        mse, local = compare((rows, bounds, groups), new, times, width, height, period, parent, max_window, batch)
        bad = (local > LOCAL * limit) & (fine > FINEST)
        n_bad = int(bad.sum())
        if best is None or mse < best[0]:
            best = (mse, new)
        # stop when it's good enough, or when finer steps have stopped helping (some blobs
        # only share their area with the one that needs them)
        good = mse <= 1.25 * limit
        if good and (n_bad == 0 or (last and n_bad > 0.8 * last[1] and mse > 0.9 * last[0])):
            break
        last = (mse, n_bad)
        if n_bad:
            fine[bad] *= 0.25                             # first the blobs that stand out
        else:
            fine *= max(0.5, math.sqrt(limit / mse))      # none does: all a little finer
    mse, new = best
    db = -10.0 * math.log10(max(mse, 1e-10))
    if log:
        log(f"[round] values rounded: {db:.1f} dB from the unrounded picture (aim {error_db:.1f} dB)")
    return (*new, db)
