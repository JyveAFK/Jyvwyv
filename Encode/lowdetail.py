#!/usr/bin/env python3
"""Low-detail versions of .jyvw files, saved beside them, for slow connections and slow machines.

    python lowdetail.py film_scenes/ --test             # try settings on short samples, recommend some
    python lowdetail.py film_scenes/ --use-test         # make the files, as the test recommended
    python lowdetail.py film_scenes/                    # or make every level in every colour setting
    python lowdetail.py film_scenes/ --levels 50,25 --colour-bits 8,mixed   # or choose yourself
    python lowdetail.py clip.jyvw --levels 25 --colour-bits 4

The input is one file, a scene folder made by encode.py, or any folder of .jyvw files. Beside
scene_007.jyvw it writes scene_007_low50_mixed.jyvw, scene_007_low25_4bit.jyvw and so on. The
number is the size aimed for, in percent of the original file, so a lower number is a smaller
file; the end says how many bits its colours take. A .jyvwlist file, named after the input, lists every file with its versions, for the players.

Each level starts from the one above it. Blobs the picture misses least go first, the rest
grow and move to hide the gaps (see jyvenc/lowdetail.py). That slow part is done once per
level, and every colour setting is written from the same blobs. The source video isn't needed.
"""

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from jyvenc import assemble as ASM
from jyvenc import colour_bits as CB
from jyvenc import io as SIO
from jyvenc import lowdetail as LD
from jyvenc import model as M
from jyvenc import render as R
from jyvenc import sound as SND
from encode import fmt_time, log

LIST_FORMAT = "jyvw-list"
LOW_NAME = re.compile(r"_low\d+(_(\d+bit|mixed))?$")     # without the end: made before there were colour settings
COLOURS = ("16", "8", "4", "mixed")
TEST_FOLDER = "lowdetail_test"
FEWER = 1.08                         # the fewer blobs are left, the more bytes each takes
CLOSE, SOFT = 0.95, 0.88             # SSIM: from here on a level looks close to the original / soft but fine


def low_path(path, level, mode):
    return f"{os.path.splitext(path)[0]}_low{level}_{mode if mode == 'mixed' else mode + 'bit'}.jyvw"


def find_files(path):
    """The original files of an input, in playing order, and where its list goes."""
    if os.path.isfile(path):
        return [path], os.path.splitext(path)[0] + ".jyvwlist"
    if not os.path.isdir(path):
        raise ASM.AssembleError(f"{path} not found")
    if os.path.exists(os.path.join(path, "manifest.json")):
        raise ASM.AssembleError(f"{path} is a stream folder; make the low versions of the file it was cut from")
    name = os.path.basename(os.path.normpath(os.path.abspath(path)))
    out = os.path.join(path, name + ".jyvwlist")
    if os.path.exists(os.path.join(path, "scenes.json")):
        info = ASM.read_scene_list(path)
        files = [os.path.join(path, sc["file"]) for sc in info["scenes"] if sc.get("file")]
        files = [f for f in files if os.path.exists(f)]
        if len(files) < len(info["scenes"]):
            log(f"[note] {len(info['scenes']) - len(files)} scene(s) aren't encoded yet: left out")
    else:
        number = lambda f: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", f)]
        files = [os.path.join(path, f) for f in sorted(os.listdir(path), key=number)
                 if f.endswith(".jyvw") and not LOW_NAME.search(os.path.splitext(f)[0])]
    if not files:
        raise ASM.AssembleError(f"{path} has no .jyvw files")
    return files, out


def bits_counts(bits, n):
    if bits is None:
        return {"16": n}
    return {str(b): int((bits == b).sum()) for b in CB.BITS if bool((bits == b).any())}


# ---------------------------------------------------------------------------
# the list

def read_list(path):
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("format") == LIST_FORMAT:
            return {f["file"]: f for f in d["files"]}
    except (OSError, ValueError, KeyError):
        pass
    return {}


def write_list(path, files, known):
    """The list file: every original in playing order, with the versions that exist."""
    base = os.path.dirname(os.path.abspath(path))
    entries = []
    for f in files:
        rel = os.path.relpath(os.path.abspath(f), base).replace(os.sep, "/")
        e = known.get(rel)
        if e is None:
            d = SIO.load_jyvw(f)
            e = known[rel] = dict(file=rel, length=d["duration"], fps=d["fps"], aspect=d["aspect"],
                                  source_size=[d["src_w"], d["src_h"]], loop=bool(d["loop"]), bytes=0,
                                  blobs=int(d["rows"].shape[0]), bits=bits_counts(d["bits"], d["rows"].shape[0]),
                                  levels=[])
        e["bytes"] = os.path.getsize(f)
        e["levels"] = sorted((v for v in e["levels"] if os.path.exists(os.path.join(base, v["file"]))),
                             key=lambda v: (-v["level"], ("32", *COLOURS).index(v.get("colour", "mixed"))))
        entries.append(e)
    data = dict(format=LIST_FORMAT, version=1, files=entries)
    SND.add_to_list(data, path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# making the levels

def iterations(a, low):
    return max(60, math.ceil(a.effort * len(low.times) / a.batch))


def make_level(low, level, in_size, a, bytes_per_blob, trial):
    """Bring low down to `level` percent of in_size bytes. bytes_per_blob: in the level above,
    None for the first level. trial(): the same for the blobs as they are now. Returns False
    when the level above is already this small."""
    want = in_size * level / 100.0
    k = lambda per_blob: max(1, round((want - SIO.HEADER_V4) / per_blob))
    aim = k(bytes_per_blob or trial())
    if aim >= low.n:
        if bytes_per_blob is None:
            log(f"[low] {level}%: rounding and fewer colour bits alone get there, no blobs dropped")
        return bytes_per_blob is None
    low.reduce(aim, iterations(a, low), adjust=lambda: k(FEWER * trial()), note=f"{level}%, ")
    return True


def process(path, levels, modes, a, dev, list_path, known, files):
    """Write the levels of one file, each in every colour setting of modes. All settings of a
    level start from the same blobs, so their sizes differ a little; the blob
    count is chosen so that mixed (or without it the first one asked for) gets the level's size."""
    d = SIO.load_jyvw(path)
    in_size, n = os.path.getsize(path), d["rows"].shape[0]
    low = LD.LowDetail(d, dev, a.width, a.batch, log=log)
    base = os.path.dirname(os.path.abspath(list_path))
    rel = os.path.relpath(os.path.abspath(path), base).replace(os.sep, "/")
    tmp = path + ".trial"
    per_blob = None
    main_mode = "mixed" if "mixed" in modes else modes[0]

    def trial():
        # rounded and compressed like the real thing, so the size is right
        had = low.bits
        low.choose_bits(main_mode, low.aim())
        size = low.save(tmp, low.aim(), passes=1)
        low.bits = had
        os.remove(tmp)
        return (size - SIO.HEADER_V4) / low.n

    for level in sorted(levels, reverse=True):
        if not make_level(low, level, in_size, a, per_blob, trial):
            log(f"[low] {level}%: the level above is already this small, so it is left out")
            continue
        exact, had = low.rows, low.bits
        for mode in modes:
            low.rows, low.bits = exact, had
            low.choose_bits(mode, low.aim())
            if mode in ("4", "mixed"):                # let the blobs settle around their coarser colours
                low.refit(iterations(a, low) // 4, start=0.4)
            out = low_path(path, level, mode)
            size = low.save(out, low.aim())
            db, ss = low.file_quality(out)
            if mode == main_mode:
                per_blob = (size - SIO.HEADER_V4) / low.n
            v = dict(level=level, file=os.path.relpath(os.path.abspath(out), base).replace(os.sep, "/"), bytes=size,
                     blobs=low.n, bits=bits_counts(low.bits, low.n), db=round(db, 2), ssim=round(ss, 4), colour=mode)
            log(f"[save] {out}: {size / 1024:.1f} KiB ({100 * size / in_size:.0f}% of the original), {low.n} of {n} blobs, "
                f"colours {CB.describe(low.bits) or '16-bit'}, SSIM {ss:.3f}, {db:.2f} dB vs the original")
            write_list(list_path, files, known)
            known[rel]["levels"] = [x for x in known[rel]["levels"]
                                    if (x["level"], x.get("colour", "mixed")) != (level, mode)] + [v]
            write_list(list_path, files, known)
        low.rows, low.bits = exact, had


# ---------------------------------------------------------------------------
# the test

def cut_sample(d, start, length):
    """`length` seconds of a clip as a clip of its own: only the blobs that show then."""
    if d["duration"] <= length + 0.25 or d["loop"]:
        return d
    h = 0.5 / max(d["fps"], 1e-6)
    lo, hi = start - h, start + length - h
    rows, b = d["rows"].clone(), d["bounds"].clone()
    st, t0 = rows[:, M.LOG_ST].exp(), rows[:, M.T0]
    show = (b[:, 0] < hi) & (b[:, 1] > lo) & (t0 - 3 * st < hi) & (t0 + 3 * st > lo)
    rows, b = rows[show], b[show]
    b[:, 0], b[:, 1] = b[:, 0].clamp(min=lo) - start, b[:, 1].clamp(max=hi) - start
    rows[:, M.T0] -= start
    groups = d["groups"].clone()
    if groups.shape[0]:
        groups[:, M.G_T0] -= start
    return dict(d, rows=rows, bounds=b, parent=d["parent"][show], groups=groups, duration=length, light=None,
                bits=d["bits"][show] if d["bits"] is not None else None)


def test_file(path, levels, a, dev, out_dir):
    """Try every level and colour precision on a short sample of one file."""
    d = SIO.load_jyvw(path)
    start = max(0.0, (d["duration"] - a.seconds) / 2)
    d = cut_sample(d, start, a.seconds)
    tmp = os.path.join(out_dir, "sample.jyvw")
    light = d.get("light")
    in_size, _ = SIO.save(tmp, d["rows"], d["bounds"], d["src_w"], d["src_h"], d["aspect"], d["fps"], d["duration"],
                          compact=True, loop=d["loop"], parent=d["parent"], groups=d["groups"], light=light,
                          grey=bool(d["grey"]), matte=d["matte"], bits=d["bits"])
    low = LD.LowDetail(d, dev, a.width, a.batch, log=log)
    mid = len(low.times) // 2
    rows_out, pictures = [], []
    per_blob = None

    def write(r, b, g):
        return SIO.save(tmp, r, b, d["src_w"], d["src_h"], d["aspect"], d["fps"], d["duration"], loop=low.period > 0,
                        parent=low.parent, groups=g, light=light, grey=bool(d["grey"]), matte=d["matte"], bits=low.bits)[0]

    def trial():
        low.bits = None
        r, b, g = low.rounded(low.aim(), passes=1)
        low.choose_bits("mixed", low.aim())
        size = write(r, b, g)
        low.bits = None
        return (size - SIO.HEADER_V4) / low.n

    def variants():
        """[(name, bytes, dB, SSIM, picture, blobs per precision)] of the blobs as they are, in every colour precision."""
        aim, res = low.aim(), []
        low.bits = None
        r, b, g = low.rounded(aim)
        for mode in COLOURS:
            low.choose_bits(mode, aim)
            size = write(r, b, g)
            f = SIO.load_jyvw(tmp)
            f = [f[x].to(dev) for x in ("rows", "bounds", "parent", "groups")]
            db, ss = low.quality(*f)
            keep, low.groups = low.groups, f[3]
            with torch.no_grad():
                img = low.draw(f[0], f[1], f[2], [mid])[0]
            low.groups = keep
            res.append((mode, size, db, ss, img.clamp(0, 1).cpu().numpy(), bits_counts(low.bits, low.n)))
        low.bits = None
        return res

    for level in sorted(levels, reverse=True):
        if not make_level(low, level, in_size, a, per_blob, trial):
            continue
        res = variants()
        per_blob = (res[3][1] - SIO.HEADER_V4) / low.n
        for mode, size, db, ss, img, counts in res:
            rows_out.append(dict(level=level, colour=mode, percent=round(100 * size / in_size, 1), blobs=low.n,
                                 db=round(db, 2), ssim=round(ss, 4), bits=counts))
        pictures.append((level, res))
    os.remove(tmp)
    # side by side: the original, then every colour precision, one row per level
    name = os.path.splitext(os.path.basename(path))[0]
    W, H, bar = low.W, low.H, 16
    sheet = Image.new("RGB", (W * 5, (H + bar) * max(1, len(pictures))))
    pen = ImageDraw.Draw(sheet)
    for y, (level, res) in enumerate(pictures):
        cells = [("original", low.targets[mid].numpy())]
        cells += [(f"level {level}, {m}{'-bit' if m != 'mixed' else ''}: {100 * s / in_size:.0f}%, {db:.1f} dB",
                   (img * 255 + 0.5).astype(np.uint8)) for m, s, db, ss, img, _ in res]
        for x, (text, img) in enumerate(cells):
            sheet.paste(Image.fromarray(img), (x * W, y * (H + bar) + bar))
            pen.text((x * W + 4, y * (H + bar) + 2), text, fill=(255, 255, 255))
    sheet.save(os.path.join(out_dir, name + ".png"))
    return dict(file=os.path.basename(path), start=round(start, 3), results=rows_out, **recommend(rows_out))


def recommend(rows):
    """Which colour precision and levels suit this file."""
    levels = sorted({r["level"] for r in rows}, reverse=True)
    at = lambda level, mode: next(r for r in rows if r["level"] == level and r["colour"] == mode)
    # the smallest colour setting that costs at most half a dB at any level
    fits = [m for m in COLOURS if all(at(v, m)["db"] >= at(v, "16")["db"] - 0.5 for v in levels)]
    colour = min(fits, key=lambda m: sum(at(v, m)["percent"] for v in levels))
    good = [v for v in levels if at(v, colour)["ssim"] >= SOFT]
    return dict(colour=colour, levels=good or levels[:1])


def run_test(files, levels, a, dev, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pick = files if len(files) <= a.max_files else [files[round(i * (len(files) - 1) / (a.max_files - 1))]
                                                    for i in range(a.max_files)]
    if len(pick) < len(files):
        log(f"[test] trying {len(pick)} of {len(files)} files, spread evenly (--max-files)")
    results, t0 = [], time.time()
    for i, f in enumerate(pick):
        log(f"[test] {i + 1}/{len(pick)} {f}")
        results.append(test_file(f, levels, a, dev, out_dir))
        el = time.time() - t0
        log(f"[test] ETA {fmt_time(el / (i + 1) * (len(pick) - i - 1))}")
    # settings for files that weren't tried: what most of the tried ones got
    most = lambda xs: max(sorted(set(xs), key=str), key=xs.count)
    overall = dict(colour=most([r["colour"] for r in results]),
                   levels=[v for v in sorted(levels, reverse=True)
                           if sum(v in r["levels"] for r in results) * 2 > len(results)] or [max(levels)])
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(overall=overall, files=results), fh, indent=1)
    lines = ["Size is a share of the original. dB and SSIM say how close the picture stays to it (higher = closer).", ""]
    for r in results:
        lines.append(r["file"])
        lines.append(f"  {'level':>5} {'blobs':>7}  " + "".join(f"{m + ('-bit' if m != 'mixed' else ''):>22}"
                                                                  for m in COLOURS))
        for level in sorted({x["level"] for x in r["results"]}, reverse=True):
            row = [x for x in r["results"] if x["level"] == level]
            best = next(x for x in row if x["colour"] == r["colour"])
            look = "close" if best["ssim"] >= CLOSE else "soft" if best["ssim"] >= SOFT else "rough"
            lines.append(f"  {level:>5} {row[0]['blobs']:>7}  "
                         + "".join(f"{x['percent']:>7.1f}% {x['db']:5.1f} dB {x['ssim']:.2f}" for x in row) + f"   {look}")
        lines += [f"  suggested: --colour-bits {r['colour']} --levels {','.join(map(str, r['levels']))}", ""]
    lines.append(f"For most files: --colour-bits {overall['colour']} --levels {','.join(map(str, overall['levels']))}")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text + "\n", flush=True)
    log(f"[test] pictures and results in {out_dir}")
    log(f"[test] to make the files with these settings, file by file: python lowdetail.py \"{a.input}\" --use-test")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a .jyvw file, a scene folder from encode.py, or a folder of .jyvw files")
    p.add_argument("--levels", default="", help="sizes to make, in percent of the original file (default 50,25,10,5)")
    p.add_argument("--colour-bits", default="", help="bits per colour value: 16, 8, 4, mixed (as few "
                   "as the picture allows, blob by blob) or several, such as 8,mixed. Each gets its own files. Default: "
                   "all = 16,8,4,mixed, or with --use-test the recommended one")
    p.add_argument("--test", action="store_true", help="only try levels and colour bits on a short sample of each file, "
                   f"and recommend settings (results and pictures go in a {TEST_FOLDER} folder)")
    p.add_argument("--use-test", action="store_true", help="use what --test recommended for each file")
    p.add_argument("--seconds", type=float, default=1.0, help="--test: length of the sample, from the middle of each file")
    p.add_argument("--max-files", type=int, default=12, help="--test: try at most this many files of a folder")
    p.add_argument("--effort", type=float, default=20.0, help="how often each frame is used to refit the blobs, per level. "
                   "Higher = closer to the original, slower")
    p.add_argument("--redo", action="store_true", help="make levels again that are already there and up to date")
    p.add_argument("--width", type=int, default=320, help="resolution used for fitting and measuring")
    p.add_argument("--batch", type=int, default=4, help="frames fitted together")
    p.add_argument("--device", default="auto")
    p.add_argument("--log", default="", help="also write everything printed to this text file")
    a = p.parse_args()
    from jyvenc import logfile
    logfile.start(a.log)
    try:
        levels = sorted({int(x) for x in (a.levels or "50,25,10,5").split(",")}, reverse=True)
        if not all(1 <= v <= 99 for v in levels):
            raise ValueError
    except ValueError:
        p.error("--levels takes percentages from 1 to 99, such as 50,25,10")
    modes = list(COLOURS) if a.colour_bits in ("", "all") else list(dict.fromkeys(a.colour_bits.replace(" ", "").split(",")))
    if not set(modes) <= {"32", *COLOURS}:
        p.error("--colour-bits takes 16, 8, 4, 32, mixed or all, or several with commas between them")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(0)
    try:
        files, list_path = find_files(a.input)
        R.set_backend("auto", dev, log)
        test_dir = os.path.join(os.path.dirname(os.path.abspath(list_path)), TEST_FOLDER)
        if a.test:
            run_test(files, levels, a, dev, test_dir)
            return
        tested = {}
        if a.use_test:
            try:
                with open(os.path.join(test_dir, "results.json"), encoding="utf-8") as fh:
                    tested = json.load(fh)
            except OSError:
                raise ASM.AssembleError(f"no test results in {test_dir}: run with --test first")
        by_name = {r["file"]: r for r in tested.get("files", [])}
        known = read_list(list_path)
        t0 = time.time()
        for i, f in enumerate(files):
            use = by_name.get(os.path.basename(f), tested.get("overall"))
            want = use["levels"] if use and not a.levels else levels
            colours = [use["colour"]] if use and not a.colour_bits else modes
            rel = os.path.relpath(os.path.abspath(f), os.path.dirname(os.path.abspath(list_path))).replace(os.sep, "/")
            have = {(v["level"], v.get("colour")) for v in known.get(rel, {}).get("levels", [])
                    if os.path.exists(low_path(f, v["level"], v.get("colour", "mixed")))
                    and os.path.getmtime(low_path(f, v["level"], v.get("colour", "mixed"))) >= os.path.getmtime(f)}
            if not a.redo and {(v, m) for v in want for m in colours} <= have:
                log(f"[low] {i + 1}/{len(files)} {f}: already done (--redo makes it again)")
                continue
            log(f"[low] {i + 1}/{len(files)} {f}: {os.path.getsize(f) / 1024:.1f} KiB, levels {', '.join(map(str, want))}, "
                f"colours {', '.join(colours)}")
            if rel in known and os.path.getsize(f) != known[rel]["bytes"]:
                del known[rel]                          # the file was encoded again: old facts are out of date
            process(f, want, colours, a, dev, list_path, known, files)
            el = time.time() - t0
            log(f"[low] {i + 1}/{len(files)} done, ETA {fmt_time(el / (i + 1) * (len(files) - i - 1))}")
        write_list(list_path, files, known)
        log(f"[done] wrote {list_path}")
    except ASM.AssembleError as e:
        log(f"[error] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
