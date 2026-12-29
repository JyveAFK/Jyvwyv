#!/usr/bin/env python3
"""Make a smaller .jyvw from an existing one, without the source video.

    python shrink.py big.jyvw small.jyvw                     # just store it more compactly
    python shrink.py big.jyvw small.jyvw --keep 0.5 --refit 1000
    python shrink.py big.jyvw small.jyvw --target-kb 500 --refit 1500
    python shrink.py big.jyvw small.jyvw --colour-bits mixed --refit 500

For several low-detail versions beside the original, that the players can switch between,
use lowdetail.py.

Steps:
  1. drop the blobs the picture misses least (--keep fraction, --max-blobs, or
     --target-kb). With --refit in four rounds: after each, the rest grow a little if
     that hides the gaps, and are re-optimised to reproduce the ORIGINAL file's frames
     (the big file acts as the source video). That recovers much of the quality lost
  2. choose how many bits each blob's colour takes (--colour-bits)
  3. round every value only as finely as the picture needs (--rounding, 0 = off)
  4. write compact 60-byte records (or --full for 96-byte ones, not rounded)
"""

import argparse
import os

import torch

from jyvenc import colour_bits as CB
from jyvenc import io as SIO
from jyvenc import lowdetail as LD
from jyvenc import render as R
from encode import log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keep", type=float, help="fraction of blobs to keep (0..1)")
    g.add_argument("--max-blobs", type=int, help="keep at most this many blobs")
    g.add_argument("--target-kb", type=float, help="aim for this file size in KiB")
    p.add_argument("--full", action="store_true", help="write 96-byte full-precision records (default: 60-byte compact)")
    p.add_argument("--rounding", type=float, default=48.0, help="round every value only as finely as the picture needs: "
                   "how close (dB) it stays to the unrounded one. Higher = closer, bigger file; 0 = off")
    p.add_argument("--colour-bits", default="keep", choices=["keep", "4", "8", "16", "32", "mixed"],
                   help="bits per colour value: the same for every blob, or mixed = 4, 8 or 16 for each blob, as few as "
                   "the picture allows. keep = as in the input file (default). Files with anything but 16 need the "
                   "players from this version on")
    p.add_argument("--colour-error", type=float, default=44.0, help="for --colour-bits mixed: how close (dB) the "
                   "picture stays to the one with exact colours. Lower = more 4-bit blobs, smaller file")
    p.add_argument("--refit", type=int, default=0, help="iterations re-fitting the kept blobs to the original, in all (0 = off)")
    p.add_argument("--width", type=int, default=320, help="resolution used for refitting and the quality report")
    p.add_argument("--samples-per-second", type=float, default=0, help="frames of the original looked at per second (0 = every one, up to 24)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--device", default="auto")
    p.add_argument("--log", default="", help="also write everything printed (command line, all progress lines, final report) to this text file")
    a = p.parse_args()
    from jyvenc import logfile
    logfile.start(a.log)

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    R.set_backend("auto", dev, log)
    d = SIO.load_jyvw(a.input)
    n = d["rows"].shape[0]
    still = d["duration"] <= 0
    in_size = os.path.getsize(a.input)
    kind = "still image" if still else f"{d['duration']:.2f}s @ {d['fps']:.2f} fps"
    log(f"[load] {a.input}: {n} blobs, {in_size / 1024:.1f} KiB, {kind}")

    a.compact = not a.full
    rec = SIO.V3_BLOB_BYTES[a.compact]          # before compression, so --target-kb is an upper bound
    if a.keep is not None:
        k = int(round(n * a.keep))
    elif a.max_blobs is not None:
        k = a.max_blobs
    elif a.target_kb is not None:
        k = int((a.target_kb * 1024 - 52) // rec)
    else:
        k = n
    k = max(1, min(n, k))

    log(f"[targets] rendering the original at {a.width} wide")
    low = LD.LowDetail(d, dev, a.width, a.batch, a.samples_per_second, lr=a.lr, log=log)
    if k < n:
        log(f"[prune] keeping {k} of {n} blobs ({100 * k / n:.1f}%), "
            f"at most {(52 + k * rec) / 1024:.1f} KiB before compression ({'compact' if a.compact else 'full'})")
        if a.refit > 0:
            low.reduce(k, a.refit)
        else:
            low.keep_best(k)
            log(f"[quality] after pruning: {low.quality()[0]:.2f} dB vs the original")
    if a.colour_bits != "keep":
        low.choose_bits(a.colour_bits, a.colour_error)
        log(f"[colour] {CB.describe(low.bits)}")
    if a.refit > 0 and (k == n or a.colour_bits != "keep"):
        low.refit(a.refit if k == n else a.refit // 4, start=1.0 if k == n else 0.4)

    rows, bounds, groups = low.rounded(a.rounding if a.compact else 0.0)
    SIO.save(a.output, rows, bounds, d["src_w"], d["src_h"], d["aspect"], d["fps"], d["duration"],
             compact=a.compact, loop=low.period > 0, parent=low.parent, groups=groups, light=d.get("light"),
             grey=bool(d.get("grey")), matte=d.get("matte"), bits=low.bits)
    # report on the file as written (includes rounding)
    q, ss = low.file_quality(a.output)
    size = os.path.getsize(a.output)
    log(f"[save] {a.output}: {k} blobs, {size / 1024:.1f} KiB "
        f"({100 * size / in_size:.0f}% of the original), {q:.2f} dB vs the original")


if __name__ == "__main__":
    main()
