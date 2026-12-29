#!/usr/bin/env python3
"""Test the encoder on this machine's GPU and write the results to one file.

    python tools/gpu_test.py                                  # a few minutes on a fast GPU
    python tools/gpu_test.py --video clip.mp4                 # also encode 2 s of your own clip
    python tools/gpu_test.py --compare old_results.txt        # and show what changed since then

Makes its own short clips, runs encode.py, shrink.py, lowdetail.py, play.py and check_gpu.py on
them right through to a saved file, and measures time, GPU memory, blobs, file size
and quality (shrink.py's is against the file it started from). A step that crashes is reported and the rest still run. Everything
worth sending is in the results file (--out, gpu_test_results.txt by default).

The clips and settings are always the same, so two results files from the same
machine can be compared: run it once before a change and once after. GPU runs differ
slightly from one to the next, so small differences mean nothing.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import imageio.v2 as iio
import torch

from jyvenc import io as SIO

DATA_MARK = "# data "            # the results file's last line: everything again, for --compare
# (name, heading, format, True if a higher number is better / None if neither)
COLUMNS = [("seconds", "seconds", "{:.0f}", False), ("speed", "it/s", "{:.1f}", True),
           ("memory", "GPU GB", "{:.1f}", False), ("blobs", "blobs", "{:.0f}", None),
           ("kib", "KiB", "{:.1f}", False), ("quality", "dB", "{:.2f}", True),
           ("moving", "moving dB", "{:.2f}", True)]


def make_clips(work):
    """The synthetic clips, made once per work folder. Returns {name: path}."""
    clips = {}
    for name, script in (("test", "make_test_clip.py"), ("loop", "make_loop_clip.py"), ("dark", "make_dark_clip.py")):
        clips[name] = os.path.join(work, f"{name}_clip.mp4")
        if not os.path.exists(clips[name]):
            subprocess.run([sys.executable, os.path.join(HERE, script), clips[name]], check=True,
                           stdout=subprocess.DEVNULL)
    clips["still"] = os.path.join(work, "still.png")
    if not os.path.exists(clips["still"]):
        with iio.get_reader(clips["test"], "ffmpeg") as r:
            iio.imwrite(clips["still"], r.get_data(0))
    return clips


def make_steps(clips, work, videos, quick):
    """The steps to run: [(name, what it covers, script, arguments, file it should write)]."""
    def iters(n):
        # few enough iterations to be quick still have to include spawning and merging
        return ["--iters", str(max(60, n // 20)), "--spawn-every", "12"] if quick else ["--iters", str(n)]

    def out(name):
        return os.path.join(work, name)

    def scenes(name):
        """An encode folder, and the joined file encode.py writes in it."""
        return out(name), os.path.join(out(name), name + ".jyvw")

    steps = []

    def encode(name, about, source, args, folder=True):
        target, made = scenes(name) if folder else (out(name + ".jyvw"),) * 2
        steps.append((name, about, "encode.py", [source, target, "--fit-width", "320", "--batch", "4", *args], made))

    encode("video", "default options, two scenes", clips["test"],
           ["--max-prims", "5000", "--spawn-count", "400", *iters(1000)])
    encode("loop", "looping clip, one file", clips["loop"],
           ["--loop", "--max-prims", "5000", "--spawn-count", "400", *iters(1000)], folder=False)
    encode("still", "still image", clips["still"], ["--max-prims", "4000", *iters(800)], folder=False)
    encode("drawn", "--poses, for drawn animation", clips["test"],
           ["--seconds", "2", "--poses", "--max-prims", "4000", *iters(800)])
    encode("shapes", "--poses --big-shapes, against drawn", clips["test"],
           ["--seconds", "2", "--poses", "--big-shapes", "--max-prims", "4000", *iters(800)])
    encode("grey", "--grey, --stabilize, --holds", clips["dark"],
           ["--seconds", "2", "--grey", "--stabilize", "--holds", "drop", "--max-prims", "4000", *iters(800)])
    encode("many", "30,000 blobs: speed and memory", clips["test"],
           ["--seconds", "2", "--max-prims", "1500" if quick else "30000", "--spawn-count", "100" if quick else "2500",
            "--flow-radius", "20", *iters(1500)])
    for k, path in enumerate(videos):
        encode(f"yours{k + 1}", f"2 s of {os.path.basename(path)}", os.path.abspath(path),
               ["--seconds", "2", "--max-prims", "11500", "--spawn-count", "700", *iters(3000)])
    video = scenes("video")[1]
    steps.append(("shrink", "shrink.py, half the blobs", "shrink.py",
                  [video, out("small.jyvw"), "--keep", "0.5", "--refit", "20" if quick else "300"], out("small.jyvw")))
    steps.append(("bits", "shrink.py --colour-bits mixed", "shrink.py",
                  [video, out("bits.jyvw"), "--colour-bits", "mixed", "--refit", "20" if quick else "300"], out("bits.jyvw")))
    effort = ["--effort", "2" if quick else "20"]
    steps.append(("lowtest", "lowdetail.py --test, 1 s", "lowdetail.py", [video, "--test", "--levels", "50,25", *effort], None))
    steps.append(("low", "lowdetail.py, 50% and 25%, all colours", "lowdetail.py", [video, "--levels", "50,25", "--redo", *effort],
                  video.replace(".jyvw", "_low25_mixed.jyvw")))
    steps.append(("play", "play.py to mp4", "play.py", [video, out("played.mp4"), "--width", "640"], out("played.mp4")))
    steps.append(("renderers", "check_gpu.py", os.path.join("tools", "check_gpu.py"), [video], None))
    return steps


def last_number(pattern, text):
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def run_step(script, args, made, log_path, device):
    """Run one step in its own process. Returns its results, with "error" set if it failed."""
    if made and os.path.exists(made):
        os.remove(made)                  # so a file from an earlier run can't pass for this one's
    if device != "auto" and "check_gpu" not in script:
        args = [*args, "--device", device]
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(ROOT, script), *args], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    r = {"seconds": time.time() - t0}
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(p.stdout)
    r["speed"] = last_number(r"\b([\d.]+) it/s", p.stdout)
    r["memory"] = last_number(r"needed at once: ([\d.]+) GB", p.stdout)
    r["quality"] = last_number(r"\[report\] mean +([\d.]+) dB", p.stdout) \
        or last_number(r"\[save\].* ([\d.]+) dB vs the original", p.stdout)      # shrink.py
    r["moving"] = last_number(r"\[report\] moving areas: +([\d.]+) dB", p.stdout)
    if p.returncode != 0:
        r["error"] = f"stopped with exit code {p.returncode}"
    elif made and not os.path.exists(made):
        r["error"] = "finished without writing its file"
    elif "MISMATCH" in p.stdout or ": FAILED" in p.stdout:
        r["error"] = "GPU and CPU results differ"
    elif made and made.endswith(".jyvw"):
        r["blobs"] = int(SIO.load_jyvw(made)["rows"].shape[0])
        r["kib"] = os.path.getsize(made) / 1024
    if "error" in r:
        r["output"] = p.stdout.splitlines()[-40:]
    return {k: v for k, v in r.items() if v is not None}


def code_version():
    """A short fingerprint of the encoder's code, to tell two versions apart."""
    h = hashlib.sha256()
    for folder in (ROOT, os.path.join(ROOT, "jyvenc")):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".py"):
                with open(os.path.join(folder, name), "rb") as fh:
                    h.update(name.encode() + fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def show_table(results):
    lines = [f"{'step':10s} {'result':7s}" + "".join(f"{c[1]:>11s}" for c in COLUMNS) + "   covers"]
    for name, r in results.items():
        cells = "".join(f"{c[2].format(r[c[0]]) if c[0] in r else '-':>11s}" for c in COLUMNS)
        lines.append(f"{name:10s} {'FAILED' if 'error' in r else 'ok':7s}{cells}   {r['about']}")
    return lines


def show_changes(old, new):
    """Old and new figures side by side, for the steps that worked in both runs."""
    lines = [f"code {old['code']} -> {new['code']}" + (" (the same code)" if old["code"] == new["code"] else "")]
    for key in ("gpu", "torch", "quick"):
        if old[key] != new[key]:
            lines.append(f"careful, not a fair comparison: {key} was {old[key]}, now {new[key]}")
    for name, r in new["results"].items():
        before = old["results"].get(name)
        if before is None or before["about"] != r["about"]:
            continue
        if "error" in before or "error" in r:
            lines.append(f"{name:10s} {'FAILED' if 'error' in before else 'ok'} -> {'FAILED' if 'error' in r else 'ok'}")
            continue
        for key, heading, fmt, higher_better in COLUMNS:
            if key not in before or key not in r:
                continue
            a, b = before[key], r[key]
            change = f"{b - a:+.2f}" if "dB" in heading else f"{100 * (b - a) / a:+.0f}%" if a else ""
            word = "" if higher_better is None or fmt.format(a) == fmt.format(b) \
                else "better" if (b > a) == higher_better else "worse"
            lines.append(f"{name:10s} {heading:10s} {fmt.format(a):>9s} -> {fmt.format(b):>9s}  {change:>7s}  {word}")
    return lines


def read_results(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(DATA_MARK):
                return json.loads(line[len(DATA_MARK):])
    sys.exit(f"{path} is not a results file from this tool")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", action="append", default=[], help="also encode the first 2 s of this clip (can be repeated)")
    p.add_argument("--compare", default="", help="an earlier results file to compare with")
    p.add_argument("--out", default="gpu_test_results.txt", help="results file to write")
    p.add_argument("--work", default="gpu_test", help="folder for the clips, encodes and full logs")
    p.add_argument("--only", default="", help="run only these steps, e.g. many,shrink")
    p.add_argument("--quick", action="store_true", help="very short encodes: finds crashes, says nothing about speed or quality")
    p.add_argument("--device", default="auto", help="passed on to encode.py, shrink.py and play.py")
    a = p.parse_args()
    old = read_results(a.compare) if a.compare else None
    for path in a.video:
        if not os.path.exists(path):
            p.error(f"--video: {path} not found")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    if gpu == "none":
        print("[test] no NVIDIA GPU found by PyTorch: this will run on the CPU and take much longer")
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    steps = make_steps(make_clips(work), work, a.video, a.quick)
    if a.only:
        wanted = a.only.split(",")
        unknown = set(wanted) - {s[0] for s in steps}
        if unknown:
            p.error(f"--only: no step called {', '.join(sorted(unknown))}; there are {', '.join(s[0] for s in steps)}")
        steps = [s for s in steps if s[0] in wanted]

    results = {}
    t0 = time.time()
    for k, (name, about, script, args, made) in enumerate(steps):
        print(f"[test] {k + 1}/{len(steps)} {name}: {about} ...", flush=True)
        r = run_step(script, args, made, os.path.join(work, name + ".txt"), a.device)
        results[name] = {"about": about, **r}
        print(f"[test]     {'FAILED, ' + r['error'] if 'error' in r else 'ok'} ({r['seconds']:.0f}s)", flush=True)

    data = {"date": time.strftime("%Y-%m-%d %H:%M"), "code": code_version(), "gpu": gpu, "torch": torch.__version__,
            "quick": a.quick, "results": {n: {k: v for k, v in r.items() if k != "output"} for n, r in results.items()}}
    failed = [n for n, r in results.items() if "error" in r]
    lines = [f"encoder GPU test, {data['date']}{' (quick)' if a.quick else ''}",
             f"code {data['code']}, GPU {gpu}, torch {torch.__version__}, python {platform.python_version()}, "
             f"{platform.system()}",
             f"{len(results) - len(failed)} of {len(results)} steps ok, {time.time() - t0:.0f}s in all", ""]
    lines += show_table(results)
    if old:
        lines += ["", f"compared with {old['date']}:"] + show_changes(old, data)
    print("\n" + "\n".join(lines))
    for n in failed:
        lines += ["", f"--- {n}: {results[n]['error']}; the end of its output:"] + results[n]["output"]
    text = "\n".join(lines) + "\n\n" + DATA_MARK + json.dumps(data) + "\n"
    home = os.path.expanduser("~")
    text = text.replace(home, "~") if len(home) > 3 else text           # it has your user name in it
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"\n[test] results written to {os.path.abspath(a.out)}: this is the file to send")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
