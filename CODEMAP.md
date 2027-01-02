# Code map

JyveWyve stores video as soft, moving blobs in (x, y, t) in a `.jyvw` file; a frame
is a slice through them at one moment, so a file plays at any size, frame rate and
speed. Three parts share that one file format:

- **Encode/** (Python, PyTorch): fits blobs to a video and writes `.jyvw` files,
  plus tools to analyse, join, shrink, stream and check them.
- **Player/** (Godot 4, GDScript + compute shaders): plays `.jyvw` files on the GPU,
  with debug views, picture adjustments, folder playback and blob editing.
- **jyvw_web/** (one HTML page, three.js): plays files and streams in a browser.

The format is defined in `Encode/jyvenc/io.py` (header comment). The blob maths
(`slice_at` in `Encode/jyvenc/model.py`) is mirrored by `Player/jyvw/jyvw_slice_bin.glsl`
and by the web page's shader, so a change to either means changing all three.

How-to docs: [Encode/README.md](Encode/README.md) (install, options, recipes),
[Player/README.md](Player/README.md), [jyvw_web/README.md](jyvw_web/README.md).

## Encode/ — command-line scripts

| Script | What it does | Uses |
|---|---|---|
| `encode.py` | The encoder: video / GIF / image(s) → `.jyvw`. `Encoder` fits blobs window by window (spawning, `--big-shapes`, splitting, merging, pruning, groups, light track, `--poses`, wisp and smudge removal); `SceneFolder` handles scene-folder encodes (`scenes.json`, `--only N`, partial loading) | everything in `jyvenc/` |
| `analyze.py` | Quick look at a video; suggests settings, per scene with `--per-scene`, and writes a batch file (`--script`) into the output folder | `jyvenc/analyze.py`, `io`, `assemble.parse_numbers` |
| `assemble.py` | Joins scene files (or any clips) end to end into one `.jyvw` | `jyvenc/assemble.py` |
| `stream.py` | Cuts a `.jyvw` into short parts plus `manifest.json` for streaming | `jyvenc/stream.py` |
| `shrink.py` | Makes a smaller `.jyvw` from an existing one, no source needed | `lowdetail`, `colour_bits`, `io` |
| `lowdetail.py` | Writes low-detail versions (`_low50_mixed`, `_low25_4bit`, …: every level in every colour setting) beside a file or every scene in a folder, plus a `.jyvwlist`; `--test` tries settings on short samples and recommends some | `lowdetail`, `colour_bits`, `io`, `assemble.read_scene_list` |
| `sound.py` | Adds the source video's sound to files, scene folders and stream folders already encoded (three files beside them: regular, and low ones for slow connections) | `jyvenc/sound.py` |
| `play.py` | Reference player: renders a `.jyvw` to mp4 / png / frames at any size, fps, speed | `model`, `render`, `light`, `io` |

## Encode/jyvenc/ — the library

| Module | What it holds |
|---|---|
| `io.py` | Frame loading (ffmpeg, 16-bit, black bar detection `find_bars`, `Frames`) and the `.jyvw` reader/writer (`save`, `load_jyvw`), including flags for compact, loop, light track, greyscale and matte |
| `model.py` | Blob store (`Primitives`), the weight curve, group tracks, and `slice_at` (blob state at time t) |
| `render.py` | Differentiable PyTorch renderer for one time slice, or a batch of them (`render_frames`, used in training); `render_warp.py` is a faster NVIDIA Warp version it can switch to |
| `prep.py` | Before fitting: noise estimate, denoise, stabilise, greyscale, held frames, flash and cut checks |
| `rounding.py` | Smaller files (`--rounding`): measures how much each stored value affects the picture and rounds it to match, just before `io.save` |
| `colour_bits.py` | 4-, 8-, 16- and 32-bit blob colours mixed in one file: codes to colours and back, and choosing the bits per blob |
| `lowdetail.py` | `LowDetail`: drops the blobs the picture misses least, in rounds, and refits the rest to the original file |
| `light.py` | The light track: gain/offset grids for flashes, fitting and merging them |
| `analyze.py` | Measurements behind `analyze.py` (black bars, watched by `BarWatch`, animation, twos, faces via YuNet in `data/`, flashes) and the settings it suggests |
| `assemble.py` | Scene lists, playlists and joining; also used by `encode.py` |
| `stream.py` | Splitting into parts and loading a stream folder back |
| `sound.py` | The soundtrack: taking it from a video in the clip's own time, where it is kept, joining it for `assemble.py`; also used by `encode.py`, `stream.py` and `lowdetail.py` |
| `logfile.py` | `--log FILE`: copies console output to a file |

## Encode/tools/

`eval_jyvw.py` (quality per frame against the source), `check_gpu.py` and
`compare_devices.py` (renderer and GPU/CPU agreement), `gpu_test.py` (runs the
encoder and tools end to end on the GPU, one results file, before/after
comparison), and `make_*_clip.py`
(synthetic test clips: test, dark, loop, pan).

## Player/ — Godot project

| File | What it does |
|---|---|
| `main.tscn` | The scene: one `JyvwPlayer` node |
| `jyvw/jyvw_player.gd` | `JyvwPlayer` Control: playback, keys, HUD, key list (`KEYS`), drag-and-drop, folders (`_start_film`, `_update_film`), low-detail versions by hand or Auto and their colour settings (`set_level`, `step_colour`, `_auto_level`), zoom, black bars, loop, sharpening. Owns the renderer, debug panel and picture panel |
| `jyvw/jyvw_film.gd` | `JyvwFilm`: a folder or `.jyvwlist` played scene by scene: loads the next scenes in background threads, lets go of passed ones, picks each scene's version |
| `jyvw/jyvw_file.gd` | `JyvwFile`: reads `.jyvw` into the GPU column layout, lists what a folder plays (`folder_entries`), joins folders into one clip (`load_folder`: stream folders and the offline renderer), blob queries, editing with undo, `save_as` |
| `jyvw/jyvw_sound.gd` | `JyvwSound`: finds and plays the sound of a clip or film, high or low; the player's clock follows it (`advance`) |
| `jyvw/jyvw_renderer.gd` | `JyvwRenderer`: runs the two compute passes, changing files without a hitch (`keep_files`, `show_file`), light buffer, LUT textures, picking, offline read-back |
| `jyvw/jyvw_slice_bin.glsl` | Pass 1: slice each blob at t and bin it into 16×16 tiles |
| `jyvw/jyvw_raster.glsl` | Pass 2: blend each tile's blobs; light track, picture adjustments, debug views |
| `jyvw/jyvw_rates.gd` | `JyvwRates`: the data rates (key 2) of the version on screen, the film and every version of the scene; `rate_curve` is mirrored by `rateCurve` in the web page |
| `jyvw/jyvw_debug.gd` | `JyvwDebug`: debug panel, blob inspector, timeline, selection and blob editor |
| `jyvw/jyvw_picture.gd` | `JyvwPicture`: the C panel (brightness, contrast, saturation, LUT, greyscale, posterise) |
| `jyvw/jyvw_lut.gd` | `JyvwLut`: loads 1D gradients and 3D LUTs (images, `.cube`, Godot textures) |
| `tools/render_jyvw.gd` | Offline PNG renderer (`--script`), same options as the player |

`data/` holds sample clips.

**Reusing the player in another Godot project:** copy `Player/jyvw/` (keeping the
path `res://jyvw/`, which the renderer loads its shaders from) and add a
`JyvwPlayer` node, or use `JyvwFile` + `JyvwRenderer` directly to render into a
texture. Needs the Forward+ renderer (compute shaders).

## jyvw_web/

`index.html` is the whole web player: parsing (`parseJyvw`), the light track,
three.js shaders, file and stream sources (`fileMedia`, `streamMedia`, and `listMedia` for
`.jyvwlist` files with low-detail versions, by hand or by download speed), the soundtrack (`sound`), the data rates (`rates`), UI. Loads three.js and fzstd from
jsDelivr. `samples/` holds base64 copies of clips (`.jyvw.txt`) two stream folders and `levels/`, a
`.jyvwlist` with low-detail versions.

## Where to start for common jobs

- **New encoder option:** `build_parser()` and the relevant `Encoder` method in
  `Encode/encode.py`; document it in `Encode/README.md`; if `analyze.py` should
  suggest it, `suggest()` in `Encode/jyvenc/analyze.py` and `ORDER` in `Encode/analyze.py`.
- **File format change:** `Encode/jyvenc/io.py` (`save`, `_load_v3`; version 4 colours in `_pack_colours`, `_unpack_colours`), then
  `Player/jyvw/jyvw_file.gd` (`_read_v3`, `_read_v4_columns`, `save_as`) and `parseJyvw` in
  `jyvw_web/index.html`; `assemble`, `stream` and `shrink` pass the extra data along.
- **How blobs look or move:** `slice_at` in `Encode/jyvenc/model.py`, mirrored in
  `jyvw_slice_bin.glsl` and the web shader.
- **Player key, HUD or panel:** `Player/jyvw/jyvw_player.gd`; editing tools in
  `jyvw_debug.gd`; picture options in `jyvw_picture.gd` plus `jyvw_raster.glsl`.
- **Sound:** `Encode/jyvenc/sound.py` (which files there are (`KINDS`), where they go, and the `sound` / `sound_start` keys), `Player/jyvw/jyvw_sound.gd`
  and `sound` in `jyvw_web/index.html`, which follow the same rules.
- **Checking a change on a real GPU:** `Encode/tools/gpu_test.py`.
- **Checking quality:** `Encode/tools/eval_jyvw.py`, or `play.py` to render frames.
