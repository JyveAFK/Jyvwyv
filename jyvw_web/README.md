# JyveWyve web player

A self-contained web page (`index.html`) that plays `.jyvw` files and
JyveWyve streams in the browser with three.js (WebGL2: Chrome, Edge, Firefox,
Safari). It's the same page as the published demo.

It plays everything the current encoder writes, including the light track that
`--flash` encodes use for flashes (gunfire, explosions, white frames), in files
and in streams, and the stronger weights `--transients` gives brief blobs. The
**Flashes drawn as lighting** sample shows it.

Greyscale files (`--grey`) play as grey. Files encoded with `--crop` play as the
picture only; the black bars aren't drawn (picture adjustments and the bars are in
the Godot player for now).

Files with 4 and 8-bit colours (`--colour-bits`) play too. The debug view has a **Colour
bits** mode, and the list under it shows only the 4, 8, 16 or 32-bit blobs.

## Hosting

Put this folder on any static web server. Opening `index.html` straight from
disk (`file://`) doesn't work, because browsers block it from fetching files. To
try it locally:

```
cd jyvw_web
python -m http.server 8000
```

then open http://localhost:8000.

The page loads three.js and the zstd decoder from cdn.jsdelivr.net, and its
fonts from Google Fonts. To run with no outside requests, download those two
scripts, put them next to `index.html`, and change the two `cdn.jsdelivr.net`
addresses in it.

## Streaming your own videos

1. Make a stream folder from a finished file (or an encode folder):
   ```
   python stream.py film.jyvw web/streams/film/
   ```
2. Copy `web/streams/film/` to your server next to the player, e.g. as `streams/film/`.
3. In the player, enter `streams/film/manifest.json` in the stream box. A full
   `https://` address works too.

To open a stream from a link, add a dropdown entry the same way as the samples:
`<option value="stream:streams/film/manifest.json">Film</option>`.

A stream on **another domain** only loads if that server allows cross-origin
requests (it must send `Access-Control-Allow-Origin`). Serving the player and the
streams from the same site avoids this.

The parts are plain binary `.jyvw` files; `--base64` writes them as text
instead (`.jyvw.txt`), which only matters for hosts that serve nothing but text.
The player reads both.

## Sound

- A single `clip.jyvw` plays with `clip.ogg` if there is one beside it on the server, or the low
  versions `clip_low.opus` and `clip_low.ogg`. To play from disk, choose or drop the files
  together, or drop the sound on a clip that is playing.
- A `manifest.json` or `.jyvwlist` names its sound files, with their level and codec (`"sound"`), each for the whole
  film. A list without that plays the files with its own name, if there are any.

`encode.py`, `sound.py`, `stream.py` and `lowdetail.py` in `../Encode` write all of this.

If there are both, a list under the volume chooses between high (stereo) and low (mono), and **Shift+V** jumps
from one to the other. The change comes at the same moment of the film, once the other file is ready.
**Auto** starts with the high one. It goes low when the download speed is under six times what the high one
needs or the sound stalls, and back when there is plenty again. For low it plays Opus where the browser can.

The picture follows the sound. Between 0.8x and 1.2x the sound follows the speed and keeps its pitch;
outside that it is silent. **M** or **V** mutes. Browsers don't allow sound before the first click on a page, so until
then the picture plays without it. Safari plays Ogg from version 18.4.

Servers that support range requests (nearly all do) let the browser fetch the sound as it plays. With
one that doesn't, such as `python -m http.server`, the page fetches the whole sound file first.

## Low-detail versions

`Encode/lowdetail.py` makes smaller versions of a file, or of every scene in an encode
folder, and a `.jyvwlist` that names them all. Copy the folder to your server as it is and
enter the address of the list, e.g. `streams/film/film.jyvwlist`. To play it from disk, use
**Open stream folder…**, or drop the list and its files on the video together.

A list plays its files in order, and a **Version** box appears:

- **Auto** (the default) goes by download speed. The first file starts at its smallest
  version. Each later one gets the biggest version that the measured speed can deliver in time.
  When every file coming up has something to show, spare time goes into better versions. If
  playback has to wait for a big version, it is dropped for the smallest.
- **Full**, **Low 50%** and so on always play that version. What is already there keeps
  playing until it arrives. A file without that version plays its next bigger one.

If the low versions come in several colour settings (16, 8, 4-bit, mixed), a second box chooses
between them. Auto stays within the chosen setting. A file without it plays mixed.

A dropdown entry works too: `<option value="stream:streams/film/film.jyvwlist">Film</option>`.

## Keys and data rates

**1** shows the list of keys on the video and **2** the data rates; the buttons at the top right do the same.

The data rates are for the version on screen: an estimate for this moment, the scene's size and rate with
the change from the version before, the whole film in the version you picked, and the sound. A table compares every version of the
scene. Rates are at normal speed. "Now" spreads each blob's equal share of its file over the time the blob is on screen.

**Downloaded** is what has arrived so far, versions that were replaced or given up included. The video part is
counted. The sound part is worked out from how many seconds of it the browser holds.

## What the page does with a stream

It reads `manifest.json`, fetches the parts needed for the current time, starts
playing, and keeps the next few seconds fetched ahead of the playhead. If a part
hasn't arrived, it shows "Buffering…" and waits. Seeking fetches the parts
visible at the new time. Parts far from the playhead are freed. The buffer bar
under the position slider shows which parts are in memory (bright) or loading
(faint). "Simulate a slow connection" limits all downloads together to about
60 KB/s, so you can watch this happen.

`samples/` holds the demo clips and two demo streams (as base64 text), and
`levels/`, three scenes with low-detail versions.
