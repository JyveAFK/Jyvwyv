"""The soundtrack: one Ogg Vorbis file beside a clip or film, in the clip's own time (0.0 s of the
sound is the clip's first frame), so players only have to play both together.

Where it is and how players find it:

    clip.jyvw              clip.ogg beside it (its low-detail versions use the same file)
    film/ (scene folder)   film/film.ogg
    film.jyvwlist          "sound": the file; "sound_start" of each file: where it starts in the sound
    film_stream/           manifest.json "sound": the file (sound.ogg)

Nothing here touches the blobs, so sound can be added to a finished film.
"""

import base64
import json
import os
import re
import struct
import subprocess

TAG = "jyvenc"                      # in the file's metadata, so only our own files are replaced
RATE = 48000


class SoundError(Exception):
    pass


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args):
    r = subprocess.run([_ffmpeg(), "-hide_banner", "-nostdin", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    return r.returncode, r.stderr.decode("utf-8", "replace")


def tracks(source):
    """The sound tracks of a video, as ffmpeg describes them: ['eng, aac, 48000 Hz, stereo', ...]"""
    _, text = _run(["-i", source])
    out = []
    for m in re.finditer(r"Stream #\d+:\d+(?:\[\w+\])?(?:\((\w+)\))?: Audio: ([^\n]*)", text):
        out.append((f"{m[1]}, " if m[1] else "") + m[2].strip())
    return out


def video_clock(source):
    """(time of the first frame, exact frames per second) of a video. The time counts from the
    start of the file, as seeking does."""
    _, text = _run(["-i", source, "-map", "0:v:0", "-frames:v", "1", "-vf", "showinfo", "-f", "null", "-"])
    m = re.search(r"\bpts_time:\s*(-?[\d.]+)", text)
    r = re.search(r"\bframe_rate:\s*(\d+)/(\d+)", text)
    fps = int(r[1]) / int(r[2]) if r and int(r[1]) and int(r[2]) else 0.0
    return max(float(m[1]), 0.0) if m else 0.0, fps


def clock_ratio(fps, true_fps):
    """Clip seconds per second of the source. The encoder times frames by the rate ffmpeg prints,
    which is rounded (23.98 for 24000/1001): over two hours that is more than a second."""
    if fps <= 0 or true_fps <= 0:
        return 1.0
    used = fps * max(1, round(true_fps / fps))          # --sample-fps keeps every 2nd, 3rd ... frame
    ratio = true_fps / used
    return ratio if abs(ratio - 1.0) < 0.01 else 1.0


def is_ours(path):
    with open(path, "rb") as fh:
        return f"encoded_by={TAG}".encode() in fh.read(65536).lower()


def check_free(path, force=False):
    if os.path.exists(path) and not force and not is_ours(path):
        raise SoundError(f"{path} is already there and wasn't made by this tool, so it is left alone "
                         f"(sound.py --force replaces it)")


def _encode_args(quality, tmp):
    return ["-ac", "2", "-ar", str(RATE), "-c:a", "libvorbis", "-q:a", f"{quality:g}", "-map_metadata", "-1",
            "-metadata", f"encoded_by={TAG}", "-f", "ogg", tmp]


def extract(source, out, duration, fps, start=0.0, track=1, quality=4.0, force=False, log=print):
    """Save `duration` clip seconds of a video's sound, from `start`, as out. Returns True, or
    False if the video has no sound."""
    if not os.path.exists(source):
        raise SoundError(f"{source} not found")
    have = tracks(source)
    if not have:
        return False
    if not 1 <= track <= len(have):
        raise SoundError(f"there is no sound track {track}: {source} has {len(have)}")
    check_free(out, force)
    first, true_fps = video_clock(source)
    ratio = clock_ratio(fps, true_fps)
    begin = first + start / ratio
    # silence where the sound starts late or has gaps, so it stays in step with the picture
    af = "aresample=async=1:first_pts=0"
    if abs(ratio - 1.0) > 1e-7:
        # the clip's clock runs a touch differently: far too little to hear, but it adds up
        af += f",aresample=192000,asetrate={round(192000 / ratio)}"
    tmp = out + ".tmp"
    code, text = _run(["-v", "error", "-y", *(["-ss", f"{begin:.6f}"] if begin > 0 else []), "-i", source,
                       "-map", f"0:a:{track - 1}", "-vn", "-sn", "-dn", "-af", af, "-t", f"{duration:.6f}",
                       *_encode_args(quality, tmp)])
    if code or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SoundError(f"ffmpeg couldn't save the sound of {source}: {text.strip()[-400:] or 'no output'}")
    os.replace(tmp, out)
    log(f"[sound] {out}: {os.path.getsize(out) / 1024:.1f} KiB, from track {track} of {len(have)} ({have[track - 1]})")
    if len(have) > 1:
        log("[sound] the video has several tracks; sound.py --track N takes another one: "
            + "; ".join(f"{k + 1} = {t}" for k, t in enumerate(have)))
    return True


# ---------------------------------------------------------------------------
# finding it

def beside(path):
    """Where the sound of a .jyvw, a .jyvwlist or a scene folder belongs."""
    if os.path.isdir(path):
        full = os.path.abspath(path)
        return os.path.join(path, os.path.basename(full) + ".ogg")
    return re.sub(r"_low\d+(_(\d+bit|mixed))?$", "", os.path.splitext(path)[0]) + ".ogg"


def header(path):
    """(fps, duration) of a .jyvw file."""
    with open(path, "rb") as fh:
        h = fh.read(32)
    if len(h) < 32 or h[:4] != b"JYVW":
        raise SoundError(f"{path} isn't a .jyvw file")
    return struct.unpack_from("<ff", h, 24)


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def add_to_list(data, list_path):
    """Name the sound in a .jyvwlist's contents, if there is a file for it."""
    base = os.path.dirname(os.path.abspath(list_path))
    ogg = beside(list_path)
    data.pop("sound", None)
    if not os.path.exists(ogg):
        return
    data["sound"] = os.path.basename(ogg)
    scenes = os.path.join(base, "scenes.json")
    if os.path.exists(scenes):
        # a scene that isn't encoded yet leaves a gap in the list but not in the sound
        starts = {sc["file"]: sc["start"] for sc in _read(scenes)["scenes"] if sc.get("file")}
        for f in data["files"]:
            if f["file"] in starts:
                f["sound_start"] = starts[f["file"]]


def add_to_stream(folder, ogg):
    """Copy a sound file into a stream folder and name it in the manifest."""
    path = os.path.join(folder, "manifest.json")
    man = _read(path)
    with open(ogg, "rb") as fh:
        raw = fh.read()
    name = "sound.ogg"
    if man.get("encoding") == "base64":
        name, raw = name + ".txt", base64.b64encode(raw)
    if os.path.abspath(ogg) != os.path.abspath(os.path.join(folder, name)):
        with open(os.path.join(folder, name), "wb") as fh:
            fh.write(raw)
    man["sound"] = name
    _write(path, man)


# ---------------------------------------------------------------------------
# joined clips

def _source_of(path, info):
    """(sound file, where this clip starts in it) for one input of assemble.py, or (None, 0)."""
    if info and info.get("stream"):
        name = _read(os.path.join(path, "manifest.json")).get("sound")
        if name and name.endswith(".ogg") and os.path.exists(os.path.join(path, name)):
            return os.path.join(path, name), 0.0
        return None, 0.0
    if info and "start" in info and info.get("file"):
        folder = os.path.abspath(path)
        for _ in info["file"].split("/"):
            folder = os.path.dirname(folder)
        ogg = beside(folder)
        return (ogg, float(info["start"])) if os.path.exists(ogg) else (None, 0.0)
    ogg = beside(path)
    return (ogg, 0.0) if os.path.exists(ogg) else (None, 0.0)


def join(entries, table, out, quality=4.0, log=print):
    """The sound of clips joined by assemble(): each one's own stretch at its place, silence for
    clips without sound. Returns the file, or None if no clip has sound."""
    runs = []                                   # [file, start in it, first sample, last sample] of the output
    for (path, _, info), row in zip(entries, table):
        ogg, start = _source_of(path, info)
        a, b = round(row["start"] * RATE), round((row["start"] + row["length"]) * RATE)
        if runs and runs[-1][0] == ogg and (ogg is None or abs(runs[-1][1] + (a - runs[-1][2]) / RATE - start) < 1e-3):
            runs[-1][3] = b                     # goes straight on
        else:
            runs.append([ogg, start, a, b])
    if all(r[0] is None for r in runs):
        return None
    check_free(out)
    if any(r[0] and os.path.abspath(r[0]) == os.path.abspath(out) for r in runs):
        if len(runs) == 1:
            return out                          # a film joined in its own folder: already right
        raise SoundError(f"{out} is the sound of one of the inputs, so it can't be replaced; choose another output name")
    tmp = out + ".tmp"
    enc = subprocess.Popen([_ffmpeg(), "-v", "error", "-y", "-f", "s16le", "-ar", str(RATE), "-ac", "2", "-i", "-",
                            *_encode_args(quality, tmp)], stdin=subprocess.PIPE)
    try:
        for ogg, start, a, b in runs:
            left = (b - a) * 4
            if ogg:
                dec = subprocess.Popen([_ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{start:.6f}", "-i", ogg, "-t",
                                        f"{(b - a) / RATE:.6f}", "-f", "s16le", "-ar", str(RATE), "-ac", "2", "-"],
                                       stdout=subprocess.PIPE)
                while left > 0:
                    chunk = dec.stdout.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    enc.stdin.write(chunk)
                    left -= len(chunk)
                dec.stdout.close()
                dec.wait()
            while left > 0:                     # no sound here, or it ended early
                n = min(left, 1 << 20)
                enc.stdin.write(bytes(n))
                left -= n
    finally:
        enc.stdin.close()
        code = enc.wait()
    if code:
        raise SoundError(f"ffmpeg couldn't write {out}")
    os.replace(tmp, out)
    log(f"[sound] {out}: {os.path.getsize(out) / 1024:.1f} KiB, joined from the clips' own sound")
    return out
