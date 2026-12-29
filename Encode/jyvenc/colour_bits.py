"""Blob colours in 4, 8, 16 or 32 bits, mixed within one file (.jyvw version 4).

Every blob has a colour (red, green, blue) and a drift, how that colour changes over
its life. 16- and 32-bit blobs store both as floats, as version 3 files do. 4- and 8-bit
blobs store each as a whole-number code instead:

  colour  code 0 .. 2^bits - 1, evenly spaced from black to full (0 .. 1)
  drift   code 0 .. 2^bits - 2, the middle one meaning none. The steps are fine near none
          and coarse far from it, and count the change by the time the blob has faded out
          (its "reach"), so a slow drift of a long blob isn't lost.

Drawing doesn't change: players turn the codes back into floats when they load a file.
Neighbouring blobs still blend smoothly, whatever their precision.
"""

import torch

from . import model as M

BITS = (4, 8, 16, 32)            # in the order the file stores them
EPS = 0.001                      # the end codes are this far inside 0 and 1 (a logit can't reach them)
DRIFT_MAX = 8.0                  # largest drift a code can hold, in logits over the reach
SAMPLES = 9                      # moments of a blob's life compared when choosing its codes
CHUNK = 20000                    # blobs handled at once


def reach_of(dur, t0_rel, log_st, period=0.0):
    """How long a blob shows on the longer side of its peak, in seconds. dur and t0_rel:
    its end and peak, counted from its start."""
    r = 3.0 * log_st.exp()
    if period > 0:
        return r.clamp(max=0.5 * period).clamp(1e-3, 1e3)
    return torch.minimum(r, torch.maximum(dur - t0_rel, t0_rel)).clamp(1e-3, 1e3)


def decode_colour(code, bits):
    c = (code / (2 ** bits - 1)).clamp(EPS, 1 - EPS)
    return torch.log(c / (1 - c))


def decode_drift(code, bits, reach):
    mid = 2 ** (bits - 1) - 1
    k = (code - mid) / mid
    return k * k.abs() * DRIFT_MAX / reach


def _nearest_drift(rate, bits, reach):
    mid = 2 ** (bits - 1) - 1
    x = rate * reach / DRIFT_MAX
    return mid + torch.round(x.sign() * x.abs().clamp(max=1).sqrt() * mid)


def _codes(col, rate, dur, t0_rel, log_st, bits, period):
    n = col.shape[0]
    reach = reach_of(dur, t0_rel, log_st, period)[:, None]
    top, mid = 2 ** bits - 1, 2 ** (bits - 1) - 1
    near_c = torch.round(torch.sigmoid(col) * top)
    near_d = _nearest_drift(rate, bits, reach)
    # moments of the blob's life, and how much it shows at each
    st = log_st.exp()[:, None]
    if period > 0:
        lo, hi = -reach, reach
    else:
        lo, hi = torch.maximum(-t0_rel[:, None], -3 * st), torch.minimum((dur - t0_rel)[:, None], 3 * st)
        hi = torch.maximum(hi, lo)
    dt = lo + (hi - lo) * torch.linspace(0, 1, SAMPLES, device=col.device)[None]
    show = torch.exp(-0.5 * (dt / st) ** 2) + 1e-6                               # (n, S)
    want = torch.sigmoid(col[:, :, None] + rate[:, :, None] * dt[:, None])       # (n, C, S)
    best = torch.full_like(col, float("inf"))
    out_c, out_d = near_c.clone(), near_d.clone()
    # the nearest codes first, so they win a tie (a colour that is already a code stays put)
    around = sorted(((a, b) for a in range(-2, 3) for b in range(-3, 4)), key=lambda p: abs(p[0]) + abs(p[1]))
    for a, b in around:
        c, d = (near_c + a).clamp(0, top), (near_d + b).clamp(0, 2 * mid)
        got = torch.sigmoid(decode_colour(c, bits)[:, :, None] + decode_drift(d, bits, reach)[:, :, None] * dt[:, None])
        err = ((got - want) ** 2 * show[:, None]).sum(-1) + 1e-12 * (abs(a) + abs(b))
        better = err < best
        best = torch.where(better, err, best)
        out_c, out_d = torch.where(better, c, out_c), torch.where(better, d, out_d)
    return out_c, out_d


def to_codes(col, rate, dur, t0_rel, log_st, bits, period=0.0):
    """The codes whose colour stays closest to (col, rate) while the blob shows.
    col, rate: (N, channels) logits and logits per second. Returns (colour codes, drift codes)."""
    parts = [_codes(*(x[i:i + CHUNK] for x in (col, rate, dur, t0_rel, log_st)), bits, period)
             for i in range(0, max(1, col.shape[0]), CHUNK)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def _timing(rows, bounds):
    return bounds[:, 1] - bounds[:, 0], rows[:, M.T0] - bounds[:, 0], rows[:, M.LOG_ST]


@torch.no_grad()
def snap(rows, bounds, bits, period=0.0, quick=False):
    """rows with every 4- and 8-bit blob's colour as the file will hold it. bits: (N,).
    quick: nearest codes only (for use inside fitting)."""
    rows = rows.detach().clone()
    for b in (4, 8):
        i = (bits == b).nonzero().squeeze(1)
        if i.numel() == 0:
            continue
        r, timing = rows[i], [x[i] for x in _timing(rows, bounds)]
        reach = reach_of(*timing, period)[:, None]
        if quick:
            c = torch.round(torch.sigmoid(r[:, M.COL]) * (2 ** b - 1))
            d = _nearest_drift(r[:, M.CRATE], b, reach)
        else:
            c, d = to_codes(r[:, M.COL], r[:, M.CRATE], *timing, b, period)
        r[:, M.COL], r[:, M.CRATE] = decode_colour(c, b), decode_drift(d, b, reach)
        rows[i] = r
    return rows


@torch.no_grad()
def choose(rows, bounds, sens, error_db, period=0.0):
    """Pick 4, 8 or 16 bits for each blob, so that all the rounded colours together stay
    about error_db (PSNR) from the exact ones: 4 bits where it shows least.

    sens: rounding.measure()'s first result, how strongly each stored value acts on the picture."""
    n = rows.shape[0]
    cost = []
    for b in (4, 8):
        s = snap(rows, bounds, torch.full((n,), b, device=rows.device), period)
        cost.append((sens[:, 16:19] * (s[:, M.COL] - rows[:, M.COL]) ** 2
                     + sens[:, 19:22] * (s[:, M.CRATE] - rows[:, M.CRATE]) ** 2).sum(1))
    budget = 10.0 ** (-error_db / 10.0)
    bits = torch.full((n,), 16, device=rows.device)
    spent = 0.0
    for b, c in ((8, cost[1]), (4, cost[0] - cost[1])):       # first 16 -> 8, then 8 -> 4 with what is left
        order = torch.argsort(c)
        order = order[bits[order] == (16 if b == 8 else 8)]
        total = torch.cumsum(c[order].clamp_min(0), 0)
        take = order[spent + total <= budget * (0.5 if b == 8 else 1.0)]
        bits[take] = b
        spent += float(c[take].clamp_min(0).sum())
    return bits


def describe(bits):
    """'4-bit 6,000, 8-bit 3,000, 16-bit 500'"""
    if bits is None:
        return ""
    return ", ".join(f"{b}-bit {int((bits == b).sum()):,}" for b in BITS if bool((bits == b).any()))
