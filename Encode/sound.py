#!/usr/bin/env python3
"""Add sound to .jyvw files that are already encoded. The picture isn't touched or encoded again.

    python sound.py film/                          # a scene folder: the sound of the video it was made from
    python sound.py film/ --track 2                # its second sound track (another language, say)
    python sound.py film/ D:/video/film.mkv        # the video has moved since
    python sound.py clip.jyvw clip.mp4             # one file
    python sound.py clip.jyvw film.mp4 --start 90  # encoded with --start 90
    python sound.py film_stream/ film.mp4          # a stream.py folder
    python sound.py film.mp4 --tracks              # only list a video's sound tracks

It writes three files, which both players find by themselves: clip.ogg (Vorbis, stereo), and for
slow connections clip_low.opus and clip_low.ogg (Opus and Vorbis, mono). They go beside clip.jyvw,
as film/film.ogg and so on in a scene folder, and as sound.ogg and so on in a stream folder. A
.jyvwlist beside them and a stream's manifest.json are told about them. New encodes save their sound without this (encode.py --no-sound
leaves it out).
"""

import argparse
import json
import os
import sys
import time

from jyvenc import sound as SND


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def add(a):
    target, source, start = a.target, a.source, a.start or 0.0
    stream = scenes = False
    if os.path.isdir(target):
        stream = os.path.exists(os.path.join(target, "manifest.json"))
        scenes = not stream and os.path.exists(os.path.join(target, "scenes.json"))
        if not stream and not scenes:
            raise SND.SoundError(f"{target} has no scenes.json or manifest.json. For a folder of separate clips, "
                                 f"add sound to each .jyvw")
        with open(os.path.join(target, "manifest.json" if stream else "scenes.json"), encoding="utf-8") as fh:
            info = json.load(fh)
        fps, duration = info["fps"], info["duration"]
        if scenes:
            source = source or info.get("source", "")
            start = info.get("start", 0.0) if a.start is None else a.start
        out = os.path.join(target, "sound.ogg") if stream else SND.beside(target)
    elif target.lower().endswith(".jyvw") and os.path.exists(target):
        fps, duration = SND.header(target)
        out = SND.beside(target)
    else:
        raise SND.SoundError(f"{target} isn't a .jyvw file, a scene folder or a stream folder")
    if duration <= 0:
        raise SND.SoundError(f"{target} is a still image")
    if not source:
        raise SND.SoundError("which video has the sound? python sound.py " + target + " film.mp4")
    if not os.path.exists(source):
        raise SND.SoundError(f"{source} not found. If the video has moved: python sound.py {target} <the video>")
    log(f"[sound] {source} -> {out}")
    if not SND.extract(source, out, duration, fps, start, a.track, a.quality, a.force, log):
        raise SND.SoundError(f"{source} has no sound")
    if stream:
        SND.add_to_stream(target, out)
        if info.get("encoding") == "base64":
            for path in SND.all_files(out):
                os.remove(path)                 # they're in there as text
        return
    listed = os.path.splitext(out)[0] + ".jyvwlist"
    if os.path.exists(listed):
        with open(listed, encoding="utf-8") as fh:
            data = json.load(fh)
        SND.add_to_list(data, listed)
        SND._write(listed, data)
        log(f"[sound] added to {listed}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="a .jyvw file, a scene folder from encode.py or a stream folder from stream.py")
    p.add_argument("source", nargs="?", default="", help="the video with the sound (a scene folder knows its own)")
    p.add_argument("--track", type=int, default=1, help="which sound track of the video to take (1 = the first)")
    p.add_argument("--tracks", action="store_true", help="only list the sound tracks of the video")
    p.add_argument("--start", type=float, default=None, help="where the clip starts in the video, in seconds: the "
                   "--start it was encoded with (a scene folder knows its own)")
    p.add_argument("--quality", type=float, default=4.0, help="quality of the stereo file, -1 to 10 (4 = about "
                   "128 kbit/s). The low ones stay as they are")
    p.add_argument("--force", action="store_true", help="replace sound files that this tool didn't make")
    a = p.parse_args()
    try:
        if a.tracks:
            video = a.source or a.target
            if os.path.isdir(video):
                with open(os.path.join(video, "scenes.json"), encoding="utf-8") as fh:
                    video = json.load(fh)["source"]
            for k, t in enumerate(SND.tracks(video)):
                print(f"{k + 1}: {t}")
            return
        add(a)
    except (SND.SoundError, OSError) as e:
        log(f"[error] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
