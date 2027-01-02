"""Fewer blobs, same picture as far as possible: the work behind shrink.py and lowdetail.py.

The big file itself is the target; the source video isn't needed. Blobs go in rounds. In
each round every blob is taken away on its own to see how much worse the picture gets, and
the ones it misses least go. The rest then grow a little if that hides the gaps, and are
fitted to the original again. A small blob nobody would miss goes early; a small eye
highlight stays, which a plain size limit would throw away.
"""

import math

import torch

from . import colour_bits as CB
from . import model as M
from . import render as R
from . import rounding as RND

ROUNDS = 4
GROW = (1.1, 1.25, 1.4)
MAX_FPS = 24.0               # look at every frame, up to this rate
AIM = (36.0, 48.0)           # rounding error (dB), lowest and highest
AIM_BELOW = 12.0             # and this far below the file's own error


class LowDetail:
    """A clip (from io.load_jyvw) with fewer and fewer blobs, compared with how it started."""

    def __init__(self, d, dev, width=320, batch=4, samples_per_second=0.0, max_window=1024, lr=0.005, log=print):
        self.lr = lr
        self._sens = (None, None)
        self.d, self.dev, self.batch, self.log, self.max_window = d, dev, batch, log, max_window
        self.rows, self.bounds = d["rows"].to(dev), d["bounds"].to(dev)
        self.parent, self.groups = d["parent"].to(dev), d["groups"].to(dev)
        self.bits = d["bits"].to(dev) if d["bits"] is not None else None
        self.period, self.still = d["period"], d["duration"] <= 0
        self.W, self.H = width, max(1, round(width * d["aspect"]))
        fps = samples_per_second or min(MAX_FPS, d["fps"] or MAX_FPS)
        n = 1 if self.still else max(2, math.ceil(d["duration"] * fps - 1e-3))
        # evenly spaced over the clip, in the middle of their slots counted from the first frame
        step = d["duration"] / n
        h = 0.5 / d["fps"] if d["fps"] > 0 else 0.0
        self.times = [0.0] if self.still else [max(0.0, (i + 0.5) * step - h) for i in range(n)]
        self.col_mask = torch.ones(M.D, device=dev)
        if self.still:
            self.col_mask[M.TEMPORAL_COLS] = 0.0
        with torch.no_grad():         # kept as bytes in ordinary memory, so long scenes fit
            self.targets = torch.cat([(self.draw(self.rows, self.bounds, self.parent, idx).clamp(0, 1) * 255 + 0.5)
                                      .byte().cpu() for idx in self._batches()])

    @property
    def n(self):
        return self.rows.shape[0]

    def _batches(self):
        return [list(range(i, min(i + self.batch, len(self.times)))) for i in range(0, len(self.times), self.batch)]

    def draw(self, rows, bounds, parent, idx):
        ts = torch.tensor([self.times[i] for i in idx], dtype=torch.float32, device=self.dev)
        sl, which = M.slice_frames(rows, bounds, ts, period=self.period, parent=parent, groups=self.groups)
        return R.render_frames(sl, which, len(idx), self.W, self.H, max_window=self.max_window)[0]

    def target(self, idx):
        return self.targets[idx].to(self.dev).float() / 255.0

    @torch.no_grad()
    def quality(self, rows=None, bounds=None, parent=None, groups=None, most=24):
        """(PSNR, SSIM) against how the clip started, over up to `most` frames."""
        from encode import ssim_frames, target_stats
        if rows is None:
            rows, bounds, parent = self.rows, self.bounds, self.parent
        keep, self.groups = self.groups, self.groups if groups is None else groups
        ids = list(range(0, len(self.times), max(1, math.ceil(len(self.times) / most))))
        se, ss = 0.0, 0.0
        for i in range(0, len(ids), self.batch):
            idx = ids[i:i + self.batch]
            img, tgt = self.draw(rows, bounds, parent, idx), self.target(idx)
            se += float(((img - tgt) ** 2).mean((1, 2, 3)).sum())
            ss += float(ssim_frames(img, tgt, *target_stats(tgt)).sum())
        self.groups = keep
        return -10 * math.log10(max(se / len(ids), 1e-10)), ss / len(ids)

    @torch.no_grad()
    def _missed(self):
        """How much squared error the picture gains without each blob, all frames together."""
        cost = torch.zeros(self.n, device=self.dev)
        for i, t in enumerate(self.times):
            ts = torch.tensor([t], dtype=torch.float32, device=self.dev)
            seen = M.shown(self.rows, self.bounds, ts, self.period)[1]
            if seen.numel() == 0:
                continue
            sl, _ = M.slice_frames(self.rows, self.bounds, ts, period=self.period, parent=self.parent, groups=self.groups)
            cost.index_add_(0, seen, R.removal_cost(sl, self.target([i])[0], self.W, self.H,
                                                    max_window=self.max_window)[:, 0])
        return cost

    def keep_best(self, k):
        """Keep the k blobs the picture would miss most."""
        if k >= self.n:
            return
        i = torch.topk(self._missed(), max(1, k)).indices.sort().values
        self.rows, self.bounds, self.parent = self.rows[i], self.bounds[i], self.parent[i]
        self.bits = self.bits[i] if self.bits is not None else None

    def grow(self):
        """Enlarge every blob by the same factor, if that brings the picture closer."""
        best, by = self.quality()[0], 1.0
        for s in GROW:
            rows = self.rows.clone()
            rows[:, M.LOG_S] += math.log(s)
            q = self.quality(rows, self.bounds, self.parent)[0]
            if q <= best:
                break
            best, by = q, s
        if by > 1:
            self.rows = self.rows.clone()
            self.rows[:, M.LOG_S] += math.log(by)
        return by

    def refit(self, iters, start=1.0, end=0.1, note=""):
        """Fit the blobs to the original again (colours as the file will hold them, see bits).
        start, end: step size at the start and end, as a share of lr."""
        from encode import ssim_frames, target_stats
        P = M.Primitives(self.dev)
        P.add(self.rows, self.bounds, parent=self.parent)
        order = []
        for it in range(1, iters + 1):
            while len(order) < self.batch:            # every frame gets its turn
                order += torch.randperm(len(self.times)).tolist()
            idx, order = order[:self.batch], order[self.batch:]
            P.raw.requires_grad_(True)
            seen = P.raw
            if self.bits is not None:                 # draw the coarse colours, keep fitting the exact ones
                seen = P.raw + (CB.snap(P.raw, P.bounds, self.bits, self.period, quick=True) - P.raw).detach()
            img, tgt = self.draw(seen, P.bounds, P.parent, idx), self.target(idx)
            loss = 0.8 * (img - tgt).abs().mean() + 0.2 * (1 - ssim_frames(img, tgt, *target_stats(tgt)).mean())
            if loss.requires_grad:
                loss.backward()
            grad = P.raw.grad
            P.raw = P.raw.detach()
            if grad is not None:
                with torch.no_grad():
                    P.adam_step(torch.nan_to_num(grad),
                                self.lr * (end + (start - end) * 0.5 * (1 + math.cos(math.pi * it / iters))), self.col_mask)
                    P.raw[:, M.OP].clamp_(-8, M.OP_MAX)
                    P.raw[:, M.COL].clamp_(-8, 8)
            if it % 200 == 0:
                self.log(f"[refit] {note}iter {it}/{iters}, loss {float(loss.detach()):.4f}")
        self.rows = P.raw.detach()
        if self.period > 0:
            self.rows[:, M.T0] = self.rows[:, M.T0].remainder(self.period)

    def reduce(self, k, iters, adjust=None, note=""):
        """Down to k blobs in rounds, with iters refit steps in all. adjust() -> a new k,
        asked for before the last round."""
        start = self.n
        for r in range(1, ROUNDS + 1):
            last = r == ROUNDS
            if last and adjust:
                k = min(self.n, max(1, adjust()))
            self.keep_best(round(start * (k / start) ** (r / ROUNDS)) if not last else k)
            by = self.grow()
            its = iters // 2 if last else iters // (2 * (ROUNDS - 1))
            before, rows = self.quality(), self.rows
            if its > 0:
                self.refit(its, end=0.1 if last else 1.0, note=f"{note}round {r}/{ROUNDS}, ")
            db, ss = self.quality()
            if db < before[0]:            # few blobs went, and steps this big only shook the rest
                self.rows, (db, ss) = rows, before
                self.lr *= 0.5
            self.log(f"[low] {note}round {r}/{ROUNDS}: {self.n} blobs{f', grown {by}x' if by > 1 else ''}, "
                     f"{db:.2f} dB, SSIM {ss:.3f} vs the original")

    def sens(self):
        """rounding.measure() of the blobs as they are, kept until they change."""
        if self._sens[0] is not self.rows:
            times = RND.with_midpoints(RND.frame_times(self.d["duration"], self.d["fps"]))
            self._sens = (self.rows, RND.measure(self.rows, self.bounds, times, self.W, self.H, self.period,
                                                 self.parent, self.groups, self.max_window, min(self.batch, RND.BATCH)))
        return self._sens[1]

    def choose_bits(self, mode, error_db):
        """mode: 'keep', 'mixed' or a number of bits. Sets self.bits."""
        if mode == "keep":
            return
        if mode != "mixed":
            self.bits = torch.full((self.n,), int(mode), device=self.dev)
            return
        self.bits = CB.choose(self.rows, self.bounds, self.sens()[0], error_db, self.period)

    def rounded(self, error_db, passes=6):
        """(rows, bounds, groups) ready for io.save: colours snapped to their bits, every
        value rounded so all of it stays about error_db from the exact picture (0 = not).
        passes: tries at getting there; 1 is enough to judge the size."""
        rows = self.rows if self.bits is None else CB.snap(self.rows, self.bounds, self.bits, self.period)
        if error_db <= 0:
            return rows, self.bounds, self.groups
        return RND.round_blobs(rows, self.bounds, RND.frame_times(self.d["duration"], self.d["fps"]), self.W, self.H,
                               error_db, period=self.period, parent=self.parent, groups=self.groups,
                               max_window=self.max_window, batch=self.batch, bits=self.bits, passes=passes,
                               sens=self.sens())[:3]

    def aim(self):
        """How fine the rounding has to be: well below the error the clip already has."""
        return min(max(self.quality()[0] + AIM_BELOW, AIM[0]), AIM[1])

    def save(self, path, error_db, passes=6):
        from . import io as SIO
        d = self.d
        rows, bounds, groups = self.rounded(error_db, passes)
        return SIO.save(path, rows, bounds, d["src_w"], d["src_h"], d["aspect"], d["fps"], d["duration"],
                        loop=self.period > 0, parent=self.parent, groups=groups, light=d.get("light"),
                        grey=bool(d.get("grey")), matte=d.get("matte"), bits=self.bits)[0]

    def file_quality(self, path):
        """(PSNR, SSIM) of a finished file against how the clip started."""
        from . import io as SIO
        f = SIO.load_jyvw(path)
        return self.quality(f["rows"].to(self.dev), f["bounds"].to(self.dev), f["parent"].to(self.dev),
                            f["groups"].to(self.dev))
