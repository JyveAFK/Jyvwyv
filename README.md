# JyveWyve

JyveWyve stores video as soft, moving blobs in (x, y, t), in a `.jyvw` file. A
displayed frame is a slice through those blobs at one moment, so the same file
plays at **any resolution, any frame rate and any speed**: slow motion and frame
stepping blend smoothly between source frames instead of repeating them.

The repository has three parts:

| Folder | What it is | Docs |
|---|---|---|
| [`Encode/`](Encode) | The encoder (Python, PyTorch): video, GIF or images → `.jyvw`, plus `analyze.py` to suggest settings, and tools to join scenes, shrink files, cut streams and render frames | [Encode/README.md](Encode/README.md) |
| [`Player/`](Player) | The Godot 4 player: plays `.jyvw` files and folders on the GPU, with picture adjustments, debug views and blob editing | [Player/README.md](Player/README.md) |
| [`jyvw_web/`](jyvw_web) | The web player: one HTML page (three.js) that plays files and streams in a browser | [jyvw_web/README.md](jyvw_web/README.md) |

## Quick start

1. Install the encoder: [Encode/README.md](Encode/README.md), section 1.
2. Suggest settings and encode:

   ```
   python Encode/analyze.py clip.mp4
   python Encode/encode.py clip.mp4 clip.jyvw   (with the suggested options)
   ```

3. Open `Player/` in Godot 4 and run it, then drop `clip.jyvw` (or a folder of
   scenes) on the window.

For a long video, `analyze.py film.mp4 --script film.bat` writes a batch file
that encodes each scene with its own settings and joins them at the end; see
the encoder README.

## For developers

[CODEMAP.md](CODEMAP.md) lists every script and what it connects to. The file
format is described at the top of `Encode/jyvenc/io.py`.

## Licence

GPL-3.0, see [LICENSE](LICENSE). The face detector model in
`Encode/jyvenc/data/` has its own licence (`LICENSE_yunet.txt`).
