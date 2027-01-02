class_name JyvwPlayer
extends Control
## Plays an .jyvw file at any resolution, frame rate and speed.
## Rendering runs on the main RenderingDevice; the frame is shown through a Texture2DRD.
##
## Keys: Space play/pause, Left/Right step a frame (Shift = 1/10 frame), Up/Down speed x2 / /2
##       (Shift = 5% steps), V sound on/off (Shift = high / low quality),
##       Ctrl+Up/Down volume, R reverse, F nearest/linear filter,
##       1 list of keys, 2 data rates (see JyvwRates), H toggle the status text,
##       Shift+1-6 render width presets (0 = match window), Home restart, mouse wheel scrubs. Drop a .jyvw file on the window to open it,
##       or a folder to play its files in order (an encode.py scene folder, a stream.py folder or
##       any folder of .jyvw files); PageUp / PageDown jump between its files.
## Low-detail versions (scene_007_low25.jyvw, made by Encode/lowdetail.py): , and . step to a
## smaller / bigger one, A picks by itself: smaller when playback can't keep up.
## / goes to the next colour setting (16, 8, 4-bit or mixed) of the same size.
## [ / ] sharpen less / more. C picture panel (brightness, contrast, saturation, colour
## correction, greyscale, posterise).
## Zoom: Ctrl+wheel (at the cursor) or + / -, middle- or right-drag pans, Z resets. The zoomed
## part is rendered at full resolution, not magnified.
## Debug (D): P hides the panel (the debug view stays), M cycle view, B show only the
## 4 / 8 / 16 / 32-bit blobs, O outlines,
## click the image to inspect a blob, Esc clear selection.
## Editing (debug panel open): click selects a blob, Shift+drag box-selects the blobs whose
## centres are inside, Shift+click adds or removes one blob, Del deletes the selection, Alt+wheel
## scales the selected blobs, the panel edits the clicked blob (size, angle, weight, colour,
## pin, life), Ctrl+Z undoes, Ctrl+S saves a copy with the edits and without the deleted blobs.

@export_file("*.jyvw") var jyvw_path := "res://data/test_clip.jyvw"
@export var render_width := 0                    ## fixed render width in pixels, 0 = match on-screen size
@export_range(0.05, 2.0, 0.05) var render_scale := 1.0  ## multiplier when render_width is 0
@export var speed := 1.0                         ## playback speed, negative plays backwards
@export var playing := true
@export var loop := true                         ## at the end, start again (a folder: back to its first file); L toggles
@export var tile_cap := 1024                     ## max blobs per 16x16 tile (raise if HUD shows overflow)
@export var smooth_filter := true                ## linear upscaling of the rendered texture on screen
@export var show_hud := true                     ## status text (H toggles)
@export var show_keys := false                   ## list of keys (1 toggles)
@export var show_rates := false                  ## data rates of the video and sound (2 toggles)
@export var background := Color.BLACK
@export_range(0.0, 1.5, 0.05) var sharpen := 0.0   ## light sharpening of the displayed frame (0 = off)
@export var debug_enabled := false              ## show the debug panel on start (toggle with D)
@export_dir var jyvw_folder := ""                ## play a folder instead of jyvw_path (when set)
@export_range(1, 100) var level := 100           ## version to play: 100 = the original, 25 = its _low25 version
@export_enum("mixed", "4", "8", "16", "32") var level_colour := "mixed"   ## colour setting of the low-detail version to play
@export var auto_level := false                  ## pick the version by how well playback keeps up

@export_group("Sound")
@export var sound_on := true                     ## play the .ogg that belongs to the clip or film (V toggles)
@export var sound_low := false                   ## play the small mono version (Shift+V toggles)
@export_range(0.0, 1.0, 0.05) var sound_volume := 1.0
@export var sound_min_speed := 0.8               ## the sound follows the speed between these two ...
@export var sound_max_speed := 1.2               ## ... and is silent outside them

@export_group("Picture")
## Picture adjustments, the same maths as WorldEnvironment's adjustment_* settings.
@export var adjustments_enabled := false
@export_range(0.01, 8.0, 0.01) var brightness := 1.0
@export_range(0.01, 8.0, 0.01) var contrast := 1.0
@export_range(0.01, 8.0, 0.01) var saturation := 1.0
## A 1D gradient (GradientTexture1D or any Texture2D: per-channel lookup) or a Texture3D LUT.
@export var color_correction: Texture
@export var greyscale := false
@export_range(0, 64) var posterize_levels := 0  ## steps per channel, 0 = off
@export var posterize_dither := false
@export var show_picture_panel := false

const WIDTH_PRESETS := [160, 320, 640, 1280, 1920, 3840]
const ZOOM_MAX := 32.0
const KEYS := [
	["1", "this list"], ["2", "data rates"],
	["H", "status text"], ["Space", "play / pause"],
	["Left / Right", "step a frame (Shift: 1/10)"], ["Up / Down", "speed x2 / half (Shift: 5% steps)"],
	["R", "play backwards"], ["Home", "back to the start"],
	["L", "loop on / off"], ["Mouse wheel", "scrub"],
	["PageUp / PageDown", "previous / next file of a folder"], [", / .", "smaller / bigger version"],
	["/", "next colour setting of the low versions"], ["A", "pick the version automatically"],
	["V", "sound on / off (Shift: high / low)"], ["Ctrl + Up / Down", "volume"],
	["+ / -, Ctrl + wheel", "zoom"], ["Middle / right drag", "move the zoomed picture"],
	["Z", "reset the zoom"], ["[ / ]", "sharpen less / more"],
	["Shift + 1 to 6", "draw 160 to 3840 pixels wide"], ["0", "draw at the window's size"],
	["F", "smooth / blocky scaling"], ["C", "picture panel"],
	["D", "debug view and editing"], ["P, M, B, O", "its panel, view, colour bits, outlines"],
]

var zoom := 1.0                                  ## 1 = whole frame
var view_centre := Vector2(-1, -1)               ## centre of the view, normalised units (x 0..1, y 0..aspect)
var _panning := false

var file: JyvwFile                               ## what is on screen: the file, or a folder's scene playing now
var film: JyvwFilm                               ## the folder being played scene by scene, else null
var renderer: JyvwRenderer
var time := 0.0                                  ## playback time (in a folder: from the start of the film)

var _view: TextureRect
var _hud: Label
var _keys: PanelContainer
var _rates: JyvwRates
var _tex := Texture2DRD.new()
var _stats := {"live": 0, "max_tile": 0, "overflow": 0}
var _stats_timer := 0.0
var _render_size := Vector2i.ZERO
var _debug: JyvwDebug
var _timings := {}
var _pick_request := Vector2i(-1, -1)
var _pick_result := -2                           ## -2 = nothing pending
var _pick_toggle := false                        ## the pending pick adds/removes a blob (Shift+click)
var _sharpen_mat: ShaderMaterial
var _matte_bg: ColorRect                         ## the full frame, black: bars around a cropped picture
var _picture: JyvwPicture
var _lut := {}                                   ## colour correction: kind, size, rgba, name
var _lut_dirty := false
var _thread: Thread
var _loading := ""                               ## progress text while a folder loads
var _box_from := Vector2(-1, -1)                 ## Shift+drag box select, screen position
var _box_to := Vector2(-1, -1)
var _dicDrawn := {}                              ## what the picture on screen was drawn from
var _intFramesToDraw := 0                        ## frames still to draw after the last change
var _bolStatsOld := true                         ## drawn since the HUD's numbers were read
var _bits_text := ""                             ## how many blobs have 4, 8, 16, 32-bit colours
var _levels: Array = [100]                       ## versions there are, biggest first
var _dicVersions := {}                           ## a single file's versions, level -> {colour setting: path} (empty for a folder)
var _dicLoaded := {}                             ## versions kept in memory, [level, colour setting] -> JyvwFile
var _colours: Array = []                         ## colour settings there are for the low-detail versions
var _strShown := "mixed"                         ## the colour setting on screen
var _intShown := 100                             ## the version on screen
var _dicTooSlow := {}                            ## versions Auto found too slow, level -> {until, wait}
var _fltAutoClock := 0.0                         ## seconds Auto has been on
var _fltAutoTime := 0.0                          ## how long playback has been slow (below 0) or easy (above)
var _fltAutoWait := 0.0                          ## seconds before Auto looks again
var _vc2AutoSize := Vector2i.ZERO                ## render size _dicTooSlow was found at
var _opening: JyvwFilm                           ## a folder just opened, until its first scene is loaded
var _old_films: Array[JyvwFilm] = []             ## closed ones whose threads are still finishing
var _sound := JyvwSound.new()
var _strSoundFor := ""                           ## what was opened, for finding its sound
var _fltSoundStart := 0.0                        ## where a single file starts in it
var scene_shown := 0                             ## the scene of the film on screen
var _waiting := false                            ## the clock stands still until a scene has loaded
var _slice := 0.0                                ## the moment of `file` on screen
var _message := ""
var _message_time := 0.0

## Light unsharp mask on the rendered frame: the 3x3 blur is subtracted and the
## result kept inside the range of the neighbouring pixels, so edges crisp up
## without bright or dark halos.
const SHARPEN_SHADER := """
shader_type canvas_item;
uniform float amount = 0.0;
uniform float radius = 1.0;   // texels: one source pixel on screen, at least 1
void fragment() {
	vec4 c = texture(TEXTURE, UV);
	if (amount > 0.0) {
		vec2 px = TEXTURE_PIXEL_SIZE * radius;
		vec3 n = texture(TEXTURE, UV + vec2(0.0, -px.y)).rgb;
		vec3 s = texture(TEXTURE, UV + vec2(0.0, px.y)).rgb;
		vec3 e = texture(TEXTURE, UV + vec2(px.x, 0.0)).rgb;
		vec3 w = texture(TEXTURE, UV + vec2(-px.x, 0.0)).rgb;
		vec3 ne = texture(TEXTURE, UV + vec2(px.x, -px.y)).rgb;
		vec3 nw = texture(TEXTURE, UV + vec2(-px.x, -px.y)).rgb;
		vec3 se = texture(TEXTURE, UV + vec2(px.x, px.y)).rgb;
		vec3 sw = texture(TEXTURE, UV + vec2(-px.x, px.y)).rgb;
		vec3 blur = (4.0 * c.rgb + 2.0 * (n + s + e + w) + ne + nw + se + sw) / 16.0;
		// stay within the local range: crisper edges, no bright or dark halos
		vec3 lo = min(min(c.rgb, min(min(n, s), min(e, w))), min(min(ne, nw), min(se, sw)));
		vec3 hi = max(max(c.rgb, max(max(n, s), max(e, w))), max(max(ne, nw), max(se, sw)));
		c.rgb = clamp(c.rgb + amount * 2.0 * (c.rgb - blur), lo, hi);
	}
	COLOR = c;
}
"""
const _OFF := {"mode": 0, "flags": 0, "selected": 0xFFFFFFFF, "ring_sigma": 1.0, "arrow_secs": 0.25}


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	# let mouse clicks/wheel fall through to _unhandled_input (only the debug panel
	# and timeline take mouse input themselves)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var bg := ColorRect.new()
	bg.color = Color(0.08, 0.08, 0.08)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(bg)
	_matte_bg = ColorRect.new()
	_matte_bg.color = Color.BLACK
	_matte_bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_matte_bg.visible = false
	add_child(_matte_bg)
	_view = TextureRect.new()
	_view.set_anchors_preset(Control.PRESET_FULL_RECT)
	_view.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_view.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_view.texture = _tex
	_view.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var sh := Shader.new()
	sh.code = SHARPEN_SHADER
	_sharpen_mat = ShaderMaterial.new()
	_sharpen_mat.shader = sh
	_view.material = _sharpen_mat
	add_child(_view)
	add_child(_sound)
	var column := VBoxContainer.new()
	column.position = Vector2(12, 8)
	column.mouse_filter = Control.MOUSE_FILTER_IGNORE
	column.add_theme_constant_override("separation", 8)
	add_child(column)
	_hud = Label.new()
	_hud.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud.add_theme_color_override("font_outline_color", Color.BLACK)
	_hud.add_theme_constant_override("outline_size", 6)
	column.add_child(_hud)
	_rates = JyvwRates.new()
	_rates.player = self
	_rates.visible = false
	column.add_child(_rates)
	_keys = _key_list()
	_keys.visible = show_keys
	column.add_child(_keys)
	_debug = JyvwDebug.new()
	_debug.player = self
	_debug.visible = debug_enabled
	add_child(_debug)
	_picture = JyvwPicture.new()
	_picture.player = self
	_picture.visible = show_picture_panel
	add_child(_picture)
	if color_correction:
		_set_lut(JyvwLut.from_texture(color_correction), color_correction.resource_path.get_file())
	_apply_filter()
	_sound.low = sound_low
	set_sharpen(sharpen)
	get_window().files_dropped.connect(_on_files_dropped)
	if RenderingServer.get_rendering_device() == null:
		_hud.text = "JyveWyve Player needs the Forward+ or Mobile renderer (compute shaders)."
		push_error("[jyvw] no RenderingDevice: switch the project to Forward+ or Mobile")
		return
	# a path after "--" on the command line wins: godot --path . -- clip.jyvw | folder
	var args := OS.get_cmdline_user_args()
	var start := jyvw_folder if not jyvw_folder.is_empty() else jyvw_path
	for a in args:
		if not a.begins_with("--") and (DirAccess.dir_exists_absolute(a) or a.get_extension().to_lower() in ["jyvw", "stsp", "jyvwlist"]):
			start = a
			break
	open(start)


func _key_list() -> PanelContainer:
	var panel := PanelContainer.new()
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	panel.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	panel.add_theme_stylebox_override("panel", JyvwRates.backdrop())
	var text := JyvwRates.text_box()
	var cells := ""
	for k in KEYS:
		cells += "[cell][b]%s[/b][/cell][cell]%s[/cell]" % [k[0].replace("[", "[lb]"), k[1]]
	text.text = "[table=4]%s[/table]" % cells
	panel.add_child(text)
	return panel


## Open a .jyvw file, or a folder of them or .jyvwlist (played in order, see JyvwFilm).
func open(path: String) -> void:
	if _thread != null or _opening != null:
		return          # one at a time
	var versions := {}
	var clips: Array = []          # the versions of every file
	var entries: Array = []        # the files, when they play scene by scene
	_strSoundFor = path
	_fltSoundStart = 0.0
	if DirAccess.dir_exists_absolute(path) or path.get_extension().to_lower() == "jyvwlist":
		var fe := JyvwFile.folder_entries(path)
		if path.get_extension().to_lower() == "jyvwlist" and fe.get("entries", []).size() == 1:
			versions = fe.entries[0].versions        # one clip: open it as a file, so it can loop
			_fltSoundStart = fe.entries[0].get("sound_start", 0.0)
			path = fe.entries[0].path
			clips = [versions]
		else:
			clips = fe.get("entries", []).map(func(e): return e.get("versions", {100: {"": ""}}))
			if not fe.has("error") and not fe.stream and not clips.is_empty():
				entries = fe.entries
	else:
		# opening one version by name plays that one, and finds the others beside it
		var low := JyvwFile.low_level(path)
		var dir := path.get_base_dir()
		if not auto_level or low > 0:
			level = low if low > 0 else 100
		if not JyvwFile.low_colour(path).is_empty():
			level_colour = JyvwFile.low_colour(path)
		auto_level = auto_level and low == 0
		path = dir.path_join(JyvwFile.original_name(path.get_file()))
		versions = JyvwFile.versions_in(dir).get(path.get_file(), {}) if not dir.is_empty() else {}
		if versions.is_empty():
			versions = {100: {"": path}}
		clips = [versions]
	var levels: Array = []
	var found := {}
	for clip in clips:
		for v in clip:
			if not levels.has(v):
				levels.append(v)
			if v < 100:
				for c in clip[v]:
					found[c if c != "" else "mixed"] = true
	levels.sort()
	levels.reverse()
	_colours = JyvwFile.COLOURS.filter(func(c): return found.has(c))
	if not _colours.is_empty() and not _colours.has(level_colour):
		level_colour = _colours.back()
	_levels = levels if not levels.is_empty() else [100]
	level = _levels[_level_index()]
	_dicVersions = versions
	_dicLoaded = {}
	_dicTooSlow = {}
	if entries.is_empty():
		_load(path, false)
	else:
		_open_film(path, entries)


## Open a folder's files as a film; _process shows it once the first scene has loaded.
func _open_film(path: String, entries: Array) -> void:
	_loading = "opening %s ..." % path
	_thread = Thread.new()
	_thread.start(func(): _film_opened.call_deferred(JyvwFilm.open(path, entries)))


func _film_opened(f: JyvwFilm) -> void:
	_thread.wait_to_finish()
	_thread = null
	if f.error.is_empty():
		_opening = f
		f.set_version(level, level_colour)
		_loading = "loading the first scene ..."
	else:
		_open_failed(f.path, f.error)


func _open_failed(path: String, why: String) -> void:
	_loading = ""
	if file == null:
		_hud.text = "Failed to open %s\n%s" % [path, why]
	_flash_message("Failed to open %s: %s" % [path.get_file(), why])


## Wait for the first scene of a folder that was just opened, then change over to it.
func _start_film() -> void:
	if _opening.level != level or _opening.colour != level_colour:      # changed meanwhile
		_opening.set_version(level, level_colour)
	var k := 0 if not _opening.is_broken(0) else _opening.next_scene(0, 1, false)
	if k < 0:
		_open_failed(_opening.path, _opening.take_message())
		_opening = null
		return
	_opening.update(k, speed, loop)
	var f := _opening.file_for(k)
	if f == null:
		return
	_loading = ""
	_close_film()
	film = _opening
	_opening = null
	_install(f, film.path)
	scene_shown = k
	time = film.scenes[k].start


func _close_film() -> void:
	if film != null:
		film.close()
		_old_films.append(film)
	film = null
	scene_shown = 0
	_waiting = false


## Show what belongs to the present moment of the film, if it has loaded: another scene,
## or another version of this one. If not, the last picture stays and the clock waits.
func _update_film() -> void:
	var k := film.scene_at(film.clamp_time(time))
	if film.is_broken(k):           # can't be read: go past it
		var on := film.next_scene(k, -1 if speed < 0.0 else 1, loop)
		if on < 0:
			on = film.next_scene(k, 1 if speed < 0.0 else -1, false)
			playing = false
		if on < 0:
			playing = false
			return
		k = on
		time = film.scenes[k].start + (film.scenes[k].length - 2.0 * film.scenes[k].half if speed < 0.0 else 0.0)
	film.update(k, speed, loop)
	var f := film.file_for(k)
	_waiting = f == null
	if f != null:
		scene_shown = k
		if f != file:
			_show_scene(f)
		_slice = film.local_time(k, film.clamp_time(time))
		if file.loop:
			_slice = maxf(_slice, 0.0)      # don't wrap to its end
		_strShown = _version_of(f)[1]
		_intShown = _version_of(f)[0]
	# the file on screen, then the next ones, so a cut only has to swap buffers
	var keep: Array = [file]
	var next := k
	for i in 3:
		var nf := film.file_for(next) if next >= 0 else null
		if nf != null and not keep.has(nf):
			keep.append(nf)
		if next >= 0:
			next = film.next_scene(next, -1 if speed < 0.0 else 1, loop)
	RenderingServer.call_on_render_thread(renderer.keep_files.bind(keep))


func _show_scene(f: JyvwFile) -> void:
	var bolSameShape := is_equal_approx(f.aspect, file.aspect)
	file = f
	_bits_text = f.bits_text()
	_debug.set_file(f, film)
	RenderingServer.call_on_render_thread(renderer.show_file.bind(f))
	if not bolSameShape:
		_clamp_view()
	_pick_result = -2
	_pick_request = Vector2i(-1, -1)
	_redraw()


## [level, colour setting] of a file, from its name.
func _version_of(f: JyvwFile) -> Array:
	var intLow := JyvwFile.low_level(f.path)
	var strColour := JyvwFile.low_colour(f.path)
	return [intLow if intLow > 0 else 100, strColour if not strColour.is_empty() else "mixed"]


## The files played one after another, [{label, start, length}]; empty for a single file.
func segments() -> Array:
	return film.scenes if film != null else file.segments


func segment_now() -> int:
	return film.scene_at(film.clamp_time(time)) if film != null else file.segment_at(time)


## Length of what is playing: the film's, or the file's.
func duration() -> float:
	return film.duration if film != null else file.duration


## The present moment in the sound file, which has every scene, also those not encoded yet.
func _sound_time() -> float:
	if film == null:
		return _fltSoundStart + time
	var sc: Dictionary = film.scenes[film.scene_at(film.clamp_time(time))]
	return sc.sound_start + time - sc.start


## Load version `level` of what is open in the background, then show it. keep: stay at the
## same moment and zoom.
func _load(path: String, keep: bool) -> void:
	var intLevel := level
	var strColour := level_colour
	var versions := _dicVersions
	_loading = "loading %s ..." % path
	_thread = Thread.new()
	_thread.start(func():
		var f: JyvwFile
		if versions.is_empty():
			f = JyvwFile.load_folder(path, func(m): _loading = m, intLevel, strColour)
		else:
			f = JyvwFile.load_file(JyvwFile.pick_version(versions, intLevel, strColour))
		_loaded.call_deferred(f, path, intLevel, strColour, keep))


func _loaded(f: JyvwFile, path: String, intLevel: int, strColour: String, keep: bool) -> void:
	_thread.wait_to_finish()
	_thread = null
	_loading = ""
	if not f.is_valid():
		if file == null or not keep:
			_hud.text = "Failed to open %s\n%s" % [path, f.error]
		_flash_message("Failed to open %s: %s" % [path.get_file(), f.error])
		if keep:
			_stay()
		return
	if keep and (not file.deleted.is_empty() or file.edit_count() > 0):
		_stay()                     # edited while the other version was loading
		return
	if not keep:
		_close_film()
	_keep_loaded(version_key(intLevel, strColour), f)
	_intShown = intLevel
	_strShown = strColour
	_install(f, path, keep)
	if version_key(level, level_colour) != version_key(intLevel, strColour):           # another version was asked for meanwhile
		_show_level()


## Keep versions in memory for quick switching, up to about 1 GB.
func _keep_loaded(key: Array, f: JyvwFile) -> void:
	_dicLoaded[key] = f
	var intBytes := 0
	for v in _dicLoaded:
		intBytes += _dicLoaded[v].gpu_bytes.size()
	if intBytes > 1 << 30:
		_dicLoaded = {key: f}


## What tells one version from another: the original has no colour settings.
func version_key(intLevel: int, strColour: String) -> Array:
	return [intLevel, strColour if intLevel < 100 else ""]


## Go on with the version on screen.
func _stay() -> void:
	level = _intShown
	level_colour = _strShown


## Play another version (100 = the original), staying at the same moment.
## colour: "16", "8", "4" or "mixed"; left out, it stays as it is.
func set_level(intLevel: int, colour := level_colour) -> void:
	if file == null or (intLevel == level and colour == level_colour):
		return
	if not file.deleted.is_empty() or file.edit_count() > 0:
		_flash_message("This version has edits: undo them before switching (Ctrl+S in the debug view saves a copy)")
		return
	level = intLevel
	level_colour = colour
	if _thread == null:
		_show_level()


func _show_level() -> void:
	if film != null:
		film.set_version(level, level_colour)     # its scenes change over as they load
	elif not file.deleted.is_empty() or file.edit_count() > 0:
		_stay()                     # edited while another version was loading
	elif _dicLoaded.has(version_key(level, level_colour)):
		_intShown = level
		_strShown = level_colour
		_install(_dicLoaded[version_key(level, level_colour)], jyvw_path, true)
	else:
		_load(jyvw_path, true)


## Step to the next smaller (1) or bigger (-1) version by hand, which turns Auto off.
func step_level(intStep: int) -> void:
	if _levels.size() < 2:
		_flash_message("No low-detail versions here (Encode/lowdetail.py makes them)")
		return
	auto_level = false
	set_level(_levels[clampi(_level_index() + intStep, 0, _levels.size() - 1)])
	_flash_message("Version: %s" % version_name(level, level_colour))


## Go to the next colour setting of the low-detail versions, at the same size.
func step_colour() -> void:
	if _colours.size() < 2:
		_flash_message("No versions in several colour settings here (Encode/lowdetail.py makes them)")
		return
	set_level(level, _colours[(_colours.find(level_colour) + 1) % _colours.size()])
	_flash_message("Colour setting: %s%s" % [colour_name(level_colour),
		"   (for the low versions: press , for a smaller one)" if level >= 100 else ""])


static func colour_name(strColour: String) -> String:
	return strColour if strColour == "mixed" else strColour + "-bit"


## Where the version being played is in _levels.
func _level_index() -> int:
	for k in range(_levels.size() - 1, -1, -1):
		if _levels[k] >= level:
			return k
	return 0


static func level_name(intLevel: int) -> String:
	return "full" if intLevel >= 100 else "low %d%%" % intLevel


func version_name(intLevel: int, strColour: String) -> String:
	return level_name(intLevel) + (" " + colour_name(strColour) if intLevel < 100 and _colours.size() > 1 else "")


## Auto: a smaller version after 1.5 s of playback that can't keep up, a bigger one after
## 10 s that runs easily. One that was too slow is tried again after a minute, then after
## two, four and so on, or when the window size changes.
func _auto_level(delta: float) -> void:
	_fltAutoClock += delta
	if _render_size != _vc2AutoSize:
		_vc2AutoSize = _render_size
		_dicTooSlow = {}
		_fltAutoWait = 1.0
	var bolBusy := _thread != null if film == null else _waiting or not film.is_ready(scene_shown)
	if bolBusy or not playing or duration() <= 0.0 or get_window().mode == Window.MODE_MINIMIZED:
		_fltAutoWait = 1.0
	if _fltAutoWait > 0.0:
		_fltAutoWait -= delta
		_fltAutoTime = 0.0
		return
	var fltScreen := DisplayServer.screen_get_refresh_rate()
	if not (fltScreen > 0.0):       # unknown, which can also come as NaN
		fltScreen = 60.0
	var fltNow := Engine.get_frames_per_second()
	var k := _level_index()
	if fltNow < minf(maxf(file.fps, 30.0), fltScreen * 0.9):
		_fltAutoTime = minf(_fltAutoTime, 0.0) - delta
		if _fltAutoTime < -1.5:
			var fltWait: float = _dicTooSlow.get(_levels[k], {}).get("wait", 30.0) * 2.0
			_dicTooSlow[_levels[k]] = {"until": _fltAutoClock + fltWait, "wait": fltWait}
			_auto_step(k + 1)
	elif fltNow >= fltScreen * 0.9:
		_fltAutoTime = maxf(_fltAutoTime, 0.0) + delta
		if _fltAutoTime > 10.0 and k > 0 and _fltAutoClock > _dicTooSlow.get(_levels[k - 1], {}).get("until", 0.0):
			_auto_step(k - 1)
	else:
		_fltAutoTime = 0.0


func _auto_step(k: int) -> void:
	_fltAutoWait = 2.0
	if k >= 0 and k < _levels.size() and file.deleted.is_empty() and file.edit_count() == 0:
		set_level(_levels[k])


func _install(f: JyvwFile, path: String, keep := false) -> void:
	_close_renderer()
	file = f
	jyvw_path = path
	if keep:
		time = clampf(time, 0.0, f.duration)
	else:
		time = 0.0
		zoom = 1.0
		view_centre = Vector2(0.5, f.aspect * 0.5)
		_sound.open(JyvwSound.find(_strSoundFor))
	_bits_text = f.bits_text()
	_debug.set_file(file, film)
	renderer = JyvwRenderer.new(RenderingServer.get_rendering_device())
	renderer.tile_cap = tile_cap
	renderer.background = background
	RenderingServer.call_on_render_thread(_rt_setup.bind(renderer, file))
	_lut_dirty = true
	print("[jyvw] playing %s" % path)


func _rt_setup(r: JyvwRenderer, f: JyvwFile) -> void:
	var err := r.setup(f)
	if not err.is_empty():
		push_error("[jyvw] " + err)


func _close_renderer() -> void:
	if renderer:
		_tex.texture_rd_rid = RID()
		RenderingServer.call_on_render_thread(renderer.free_all)
		renderer = null


func _exit_tree() -> void:
	if _thread != null:
		_thread.wait_to_finish()
	for f in [film, _opening] + _old_films:
		if f != null:
			f.close(true)
	_close_renderer()


func _process(delta: float) -> void:
	if not _old_films.is_empty():
		_old_films = _old_films.filter(func(f): return f.is_loading())
	if _opening != null:
		_start_film()
	if file == null or renderer == null:
		if not _loading.is_empty():
			_hud.text = _loading
		return
	if playing and duration() > 0.0 and not _waiting:
		_sound.on = sound_on
		_sound.low = sound_low
		_sound.volume = sound_volume
		_sound.min_speed = sound_min_speed
		_sound.max_speed = sound_max_speed
		time += _sound.advance(delta, speed, time, _sound_time())
		if loop:
			if time < 0.0 or time >= duration():
				_sound.jumped()
			time = fposmod(time, duration())
		else:
			time = clampf(time, 0.0, duration())
			if time == 0.0 or time == duration():
				playing = false
	else:
		_sound.pause()
	if film != null:
		_update_film()
	else:
		_slice = file.slice_time(time)

	if _pick_result != -2:
		var id := _pick_result if _pick_result != JyvwRenderer.NO_BLOB else -1
		if _pick_toggle:
			_debug.toggle_selected(id)
		else:
			_debug.select(id)
		_pick_result = -2

	_layout()
	_render_size = _target_size()
	if auto_level and _levels.size() > 1:
		_auto_level(delta)
	if _lut_dirty and renderer:
		_lut_dirty = false
		_redraw()
		RenderingServer.call_on_render_thread(renderer.set_lut.bind(
			_lut.get("kind", 0), _lut.get("size", 0), _lut.get("rgba", PackedByteArray())))
	if sharpen > 0.0:
		# work at the scale of the picture's own detail: one source pixel on screen
		_sharpen_mat.set_shader_parameter("radius", maxf(1.0, _render_size.x / float(maxi(file.src_width, 1))))
	var dbg: Dictionary = _debug.params() if _debug.visible else _OFF
	var ts := _slice
	var adj := {"on": adjustments_enabled, "brightness": brightness, "contrast": contrast,
		"saturation": saturation, "greyscale": greyscale, "posterize": posterize_levels,
		"dither": posterize_dither}
	# draw only when something changed (paused, the GPU has nothing to do); with the
	# debug panel open every frame is drawn, for its timings and blob picking
	var dicWanted := {"t": ts, "size": _render_size, "zoom": zoom, "origin": view_origin(), "adjust": adj}
	if _debug.visible or dicWanted != _dicDrawn:
		_dicDrawn = dicWanted
		_redraw()
	if _intFramesToDraw > 0:
		_intFramesToDraw -= 1
		_bolStatsOld = true
		RenderingServer.call_on_render_thread(_rt_frame.bind(renderer, ts, _render_size, dbg,
			_debug.visible, file.light_at(ts), zoom, view_origin(), adj))
	if _pick_request.x >= 0:
		RenderingServer.call_on_render_thread(_rt_pick.bind(renderer, _pick_request))
		_pick_request = Vector2i(-1, -1)
	if renderer.out_tex.is_valid() and _tex.texture_rd_rid != renderer.out_tex:
		_tex.texture_rd_rid = renderer.out_tex

	_stats_timer -= delta
	if _stats_timer <= 0.0:
		_stats_timer = 0.5
		if _bolStatsOld:
			_bolStatsOld = false
			RenderingServer.call_on_render_thread(_rt_stats.bind(renderer))
		if _picture.visible:
			_picture.sync()
	_update_hud()
	_rates.update(delta)
	if _debug.visible:
		_debug.update_frame(_slice, _render_size, _timings)


## Draw the next few frames even if nothing seems to have changed (a few, so buffers
## replaced by a new size or colour correction are also let go of).
func _redraw() -> void:
	_intFramesToDraw = 6


func _rt_frame(r: JyvwRenderer, t: float, render_size: Vector2i, dbg: Dictionary, timed: bool,
		light: PackedFloat32Array, z: float, org: Vector2, adj: Dictionary) -> void:
	if r == null or not r._pipe_slice.is_valid():
		return
	r.debug_mode = dbg.mode
	r.debug_flags = dbg.flags
	r.selected_id = dbg.selected
	r.ring_sigma = dbg.ring_sigma
	r.arrow_secs = dbg.arrow_secs
	r.capture_timings = timed
	r.resize(render_size.x, render_size.y)
	r.zoom = z
	r.origin = org
	r.set_light(light)
	r.adjust = adj
	r.render(t)


func _rt_pick(r: JyvwRenderer, px: Vector2i) -> void:
	if r and r.out_tex.is_valid():
		_pick_result = r.pick(px.x, px.y)


func _rt_stats(r: JyvwRenderer) -> void:
	if r and r.out_tex.is_valid():
		_stats = r.read_stats()
		if r.capture_timings:
			_timings = r.read_timings()


## Place the full frame (black, when the file has bars) and the picture inside it.
func _layout() -> void:
	var full := Vector2(file.full_size())
	if full.x <= 0 or full.y <= 0:
		full = Vector2(1.0, file.aspect)
	var pr := file.picture_rect()
	var k := minf(size.x / full.x, size.y / full.y)
	var fs := full * k
	var fpos := (size - fs) * 0.5
	_matte_bg.visible = not file.matte.is_empty()
	_matte_bg.position = fpos
	_matte_bg.size = fs
	_view.set_anchors_preset(Control.PRESET_TOP_LEFT)
	_view.position = fpos + pr.position * fs
	_view.size = pr.size * fs


## Where the picture is drawn on screen (keep-aspect, centred), in this control's coordinates.
func image_rect() -> Rect2:
	if _render_size.x <= 0:
		return Rect2(_view.position, _view.size)
	var rs := Vector2(_render_size)
	var k := minf(_view.size.x / rs.x, _view.size.y / rs.y)
	var sz := rs * k
	return Rect2(_view.position + (_view.size - sz) * 0.5, sz)


## Top-left of the zoomed view in normalised units (x 0..1, y 0..aspect).
func view_origin() -> Vector2:
	if file == null or zoom <= 1.0:
		return Vector2.ZERO
	var half := Vector2(0.5, file.aspect * 0.5) / zoom
	return view_centre - half


## A point on screen -> normalised frame units (x 0..1, y 0..aspect), with the zoom.
func screen_to_frame(p: Vector2) -> Vector2:
	var rect := image_rect()
	var uv := (p - rect.position) / rect.size
	return view_origin() + Vector2(uv.x, uv.y * file.aspect) / zoom


## Normalised frame units -> a point on screen, with the zoom.
func frame_to_screen(n: Vector2) -> Vector2:
	var rect := image_rect()
	return rect.position + (n - view_origin()) * zoom * rect.size.x


## Zoom to z (1 = whole frame), keeping the frame point under `screen_pos` where it is.
func set_zoom(z: float, screen_pos := Vector2(-1, -1)) -> void:
	if file == null:
		return
	var rect := image_rect()
	if screen_pos.x < 0:
		screen_pos = rect.get_center()
	var anchor := screen_to_frame(screen_pos)
	if view_centre.x < 0:
		view_centre = Vector2(0.5, file.aspect * 0.5)
	zoom = clampf(z, 1.0, ZOOM_MAX)
	# move the view so the anchor stays under the cursor
	var uv := (screen_pos - rect.position) / rect.size
	var org := anchor - Vector2(uv.x, uv.y * file.aspect) / zoom
	view_centre = org + Vector2(0.5, file.aspect * 0.5) / zoom
	_clamp_view()


func pan_pixels(d: Vector2) -> void:
	if zoom <= 1.0:
		return
	view_centre -= d / (image_rect().size.x * zoom)
	_clamp_view()


func _clamp_view() -> void:
	var half := Vector2(0.5, file.aspect * 0.5) / zoom
	view_centre.x = clampf(view_centre.x, half.x, 1.0 - half.x)
	view_centre.y = clampf(view_centre.y, half.y, file.aspect - half.y)
	if zoom <= 1.0:
		view_centre = Vector2(0.5, file.aspect * 0.5)


## Jump to time t (seconds).
func seek(t: float) -> void:
	_seek(t)


## Sharpening strength for the displayed frame (0 = off, about 0.5 = light).
func set_sharpen(v: float) -> void:
	sharpen = clampf(v, 0.0, 1.5)
	if _sharpen_mat:
		_sharpen_mat.set_shader_parameter("amount", sharpen)
	if _debug:
		_debug.sync_sharpen(sharpen)


## Send edited blobs to the GPU (every value of each; see JyvwFile.blob_words).
func upload_blobs(ids: Array) -> void:
	if renderer == null or file == null:
		return
	var words := []
	for id in ids:
		words.append_array(file.blob_words(id))
	var dicSpan := {}              # an edit can change when a blob shows, and so its block
	for id in ids:
		var intBlock: int = id / JyvwFile.BLOCK
		if not dicSpan.has(intBlock):
			dicSpan[intBlock] = file.block_span(intBlock)
			file.block_spans[intBlock] = dicSpan[intBlock]
	_redraw()
	var r := renderer
	RenderingServer.call_on_render_thread(func():
		for w in words:
			r.update_blob_bytes(w[1], w[0])
		for intBlock in dicSpan:
			r.set_block_span(intBlock, dicSpan[intBlock]))


## Colour correction from a file: a gradient image, a LUT image, a .cube file or a
## Godot texture resource (see JyvwLut).
func load_lut(path: String) -> void:
	_set_lut(JyvwLut.from_path(path), path.get_file())


func clear_lut() -> void:
	_lut = {}
	_lut_dirty = true


func _set_lut(res: Dictionary, lut_name: String) -> void:
	if res.has("error"):
		push_warning("[jyvw] colour correction: " + res.error)
		_flash_message("Colour correction: " + res.error)
		return
	_lut = res
	_lut["name"] = lut_name
	_lut_dirty = true
	print("[jyvw] colour correction: %s" % lut_description())


func lut_description() -> String:
	if _lut.is_empty():
		return "Colour correction: none"
	if _lut.kind == 1:
		return "Colour correction: %s (1D gradient, %d steps)" % [_lut.name, _lut.size]
	return "Colour correction: %s (3D LUT, %d^3)" % [_lut.name, _lut.size]


func _flash_message(m: String) -> void:
	_message = m
	_message_time = 4.0
	print("[jyvw] " + m)


## Send the file's (edited) blob weights to the GPU: deleted blobs vanish at once.
func upload_weights() -> void:
	if renderer == null or file == null:
		return
	_redraw()
	var r := file.weight_column_range()
	RenderingServer.call_on_render_thread(renderer.update_blob_bytes.bind(
		file.gpu_bytes.slice(r.x, r.x + r.y), r.x))


## Render resolution: a fixed width, or the size the frame occupies on screen.
func _target_size() -> Vector2i:
	var w := render_width
	if w <= 0:
		var fit := minf(_view.size.x, _view.size.y / file.aspect)
		w = maxi(16, roundi(fit * render_scale))
	return Vector2i(w, file.height_for_width(w))


func _update_hud() -> void:
	_message_time -= get_process_delta_time()
	_hud.visible = show_hud
	if not show_hud:
		return
	var frame_dt := 1.0 / file.fps if file.fps > 0 else 0.0
	var lines := PackedStringArray()
	lines.append("%s%s   t %.3f / %.3f s   source frame %.2f   speed %sx  %s" % [
		jyvw_path.get_file() + ("/" if not segments().is_empty() else ""),
		" (looping clip)" if file.loop and film == null else "", time, duration(),
		time / frame_dt if frame_dt > 0 else 0.0, str(snappedf(speed, 0.0001)),
		("playing" if playing else "paused") + ("   loop" if loop else "   stops at end")])
	lines.append("render %dx%d (%s)   source %dx%d   display %d fps" % [
		_render_size.x, _render_size.y,
		"fixed" if render_width > 0 else "window x%.2f" % render_scale,
		file.src_width, file.src_height, Engine.get_frames_per_second()]
		+ ("   sharpen %.2f" % sharpen if sharpen > 0.0 else "")
		+ ("   zoom %.1fx (Z resets)" % zoom if zoom > 1.0 else ""))
	lines.append("blobs %d live / %d %s   busiest tile %d / %d%s" % [
		_stats.live, file.count, "in this scene" if film != null else "total", _stats.max_tile, tile_cap,
		"   OVERFLOW %d (raise tile_cap)" % _stats.overflow if _stats.overflow > 0 else ""])
	if file.version == 4 or not _bits_text.begins_with("16-bit"):
		lines.append("colours: " + _bits_text)
	if not segments().is_empty():
		var k := segment_now()
		var sg: Dictionary = segments()[k]
		lines.append("file %d / %d: %s   (starts %.2f s, %.2f s long)" % [
			k + 1, segments().size(), sg.label, sg.start, sg.length])
		if _waiting:
			lines.append("loading %s ..." % sg.label)
	if _levels.size() > 1:
		lines.append("version: %s%s   (there are: %s)" % [version_name(_intShown, _strShown),
			", auto" if auto_level else "", ", ".join(_levels.map(level_name))])
		if _colours.size() > 1:
			lines.append("colours of the low versions: %s   (there are: %s)" % [colour_name(level_colour),
				", ".join(_colours.map(colour_name))])
	if _sound.is_ready():
		lines.append("sound: %s   %s" % [_sound.path.get_file(),
			"off" if not sound_on else "%d%%" % roundi(sound_volume * 100.0) if _sound.in_range(speed)
			else "silent below %sx and above %sx" % [snappedf(sound_min_speed, 0.01), snappedf(sound_max_speed, 0.01)]])
	elif not _sound.error.is_empty():
		_flash_message("Sound: " + _sound.error)
		_sound.error = ""
	if file.grey or not file.matte.is_empty():
		lines.append(("greyscale" if file.grey else "") + ("   " if file.grey and not file.matte.is_empty() else "")
			+ ("bars: picture %dx%d in a %dx%d frame" % [file.src_width, file.src_height,
				file.matte.full_w, file.matte.full_h] if not file.matte.is_empty() else ""))
	if not _loading.is_empty():
		lines.append(_loading)
	if not file.deleted.is_empty() or file.edit_count() > 0:
		lines.append("%d blobs deleted, %d edited (Ctrl+S to save a copy, Ctrl+Z to undo)" % [
			file.deleted.size(), file.edit_count()])
	if film != null:
		var edited := film.edited_scenes().filter(func(k): return k != scene_shown)
		if not edited.is_empty():
			lines.append("also edited: %s" % ", ".join(edited.map(func(k): return film.scenes[k].label)))
		if _message_time <= 0.0:
			var problem := film.take_message()
			if not problem.is_empty():
				_flash_message(problem)
	if _message_time > 0.0:
		lines.append(_message)
	lines.append("1 keys   2 data rates   H hide this")
	_hud.text = "\n".join(lines)


func _unhandled_input(event: InputEvent) -> void:
	if file == null:
		return
	var frame_dt := 1.0 / (file.fps if file.fps > 0 else 30.0)
	if event is InputEventKey and event.pressed:
		var fine: bool = event.shift_pressed
		if _debug.visible and event.ctrl_pressed:
			if event.keycode == KEY_Z:
				_debug.undo()
				return
			if event.keycode == KEY_S:
				_debug.save_dialog()
				return
		match event.keycode:
			KEY_SPACE:
				playing = not playing
				# stopped at the end with loop off: Space plays it again from the start
				if playing and not loop and duration() > 0.0:
					if speed > 0.0 and time >= duration():
						_seek(0.0)
					elif speed < 0.0 and time <= 0.0:
						_seek(duration())
			KEY_RIGHT:
				_seek(time + frame_dt * (0.1 if fine else 1.0))
			KEY_LEFT:
				_seek(time - frame_dt * (0.1 if fine else 1.0))
			KEY_UP, KEY_DOWN:
				var intDir := 1 if event.keycode == KEY_UP else -1
				if event.ctrl_pressed:
					sound_volume = clampf(snappedf(sound_volume + 0.1 * intDir, 0.1), 0.0, 1.0)
					_flash_message("Volume: %d%%" % roundi(sound_volume * 100.0))
				elif fine:
					speed = maxf(snappedf(absf(speed) + 0.05 * intDir, 0.05), 0.05) * (-1.0 if speed < 0.0 else 1.0)
				else:
					speed *= 2.0 if intDir > 0 else 0.5
			KEY_V:
				if fine:
					if _sound.has_both():
						sound_low = not sound_low
						_flash_message("Sound: low, mono" if sound_low else "Sound: high, stereo")
					else:
						_flash_message("No second version of the sound here (Encode/sound.py makes it)")
				elif not event.ctrl_pressed:
					sound_on = not sound_on
					_flash_message("Sound on" if sound_on else "Sound off")
			KEY_R:
				speed = -speed
			KEY_HOME:
				_seek(0.0)
			KEY_L:
				loop = not loop
				var strWhat := "the folder" if not segments().is_empty() else "the clip"
				_flash_message("Loop on: after the end of %s, back to the start" % strWhat if loop
					else "Loop off: stops at the end of %s" % strWhat)
			KEY_PAGEUP, KEY_PAGEDOWN:
				if not segments().is_empty():
					var k := segment_now() + (1 if event.keycode == KEY_PAGEDOWN else -1)
					if k >= 0 and k < segments().size():
						_seek(segments()[k].start + 1e-4)
			KEY_COMMA:
				step_level(1)
			KEY_PERIOD:
				step_level(-1)
			KEY_SLASH:
				step_colour()
			KEY_A:
				auto_level = not auto_level
				_fltAutoWait = 1.0
				_flash_message("Version: auto" if auto_level else "Version: %s" % version_name(level, level_colour))
			KEY_C:
				if not event.ctrl_pressed:
					_picture.visible = not _picture.visible
					show_picture_panel = _picture.visible
					_picture.sync()
			KEY_F:
				smooth_filter = not smooth_filter
				_apply_filter()
			KEY_H:
				show_hud = not show_hud
			KEY_0:
				render_width = 0
			KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6:
				if fine:
					render_width = WIDTH_PRESETS[event.keycode - KEY_1]
				elif event.keycode == KEY_1:
					show_keys = not show_keys
					_keys.visible = show_keys
				elif event.keycode == KEY_2:
					show_rates = not show_rates
			KEY_D:
				_debug.visible = not _debug.visible
				debug_enabled = _debug.visible
			KEY_P:
				if _debug.visible:
					_debug.toggle_panel()
			KEY_M:
				if _debug.visible:
					_debug.cycle_mode()
			KEY_B:
				if _debug.visible:
					_debug.cycle_bits()
			KEY_O:
				if _debug.visible:
					_debug.toggle_outlines()
			KEY_ESCAPE:
				_debug.deselect()
			KEY_DELETE, KEY_BACKSPACE:
				if _debug.visible:
					_debug.delete_selected()
			KEY_BRACKETLEFT:
				set_sharpen(sharpen - 0.25)
			KEY_BRACKETRIGHT:
				set_sharpen(sharpen + 0.25)
			KEY_EQUAL, KEY_PLUS, KEY_KP_ADD:
				set_zoom(zoom * 1.5)
			KEY_MINUS, KEY_KP_SUBTRACT:
				set_zoom(zoom / 1.5)
			KEY_Z:
				if not event.ctrl_pressed:
					set_zoom(1.0)
	elif event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		get_viewport().gui_release_focus()      # keys back to the player after typing in the panel
		if not _debug.visible:
			return
		var rect := image_rect()
		if event.pressed:
			if event.shift_pressed:
				_box_from = event.position       # Shift: a drag box-selects, a click toggles
				_box_to = event.position
			elif rect.has_point(event.position):
				_pick_at(event.position, false)
		elif _box_from.x >= 0:
			var from := _box_from
			_box_from = Vector2(-1, -1)
			_debug.set_box(Rect2())
			if from.distance_to(event.position) < 5.0:
				if rect.has_point(event.position):
					_pick_at(event.position, true)
			else:
				var a := screen_to_frame(from)
				var b := screen_to_frame(event.position)
				var r := Rect2(a.min(b), (a - b).abs())
				_debug.add_to_selection(file.blobs_in_rect(_slice, r))
	elif event is InputEventMouseMotion and _box_from.x >= 0:
		_box_to = event.position
		_debug.set_box(Rect2(_box_from.min(_box_to), (_box_from - _box_to).abs()))
	elif event is InputEventMouseButton and (event.button_index == MOUSE_BUTTON_MIDDLE
			or event.button_index == MOUSE_BUTTON_RIGHT):
		_panning = event.pressed
	elif event is InputEventMouseMotion and _panning:
		pan_pixels(event.relative)
	elif event is InputEventMouseButton and event.pressed:
		var up: bool = event.button_index == MOUSE_BUTTON_WHEEL_UP
		var down: bool = event.button_index == MOUSE_BUTTON_WHEEL_DOWN
		if (up or down) and event.ctrl_pressed:
			set_zoom(zoom * (1.25 if up else 0.8), event.position)
		elif (up or down) and event.alt_pressed and _debug.visible:
			_debug.scale_selection(1.1 if up else 1.0 / 1.1)
		elif up:
			_seek(time + frame_dt * 0.25)
		elif down:
			_seek(time - frame_dt * 0.25)


func _pick_at(p: Vector2, toggle: bool) -> void:
	var rect := image_rect()
	var uv: Vector2 = (p - rect.position) / rect.size
	_pick_request = Vector2i(int(uv.x * _render_size.x), int(uv.y * _render_size.y))
	_pick_toggle = toggle


func _seek(t: float) -> void:
	if duration() <= 0.0:
		return
	time = fposmod(t, duration()) if loop else clampf(t, 0.0, duration())
	_sound.jumped()


func _apply_filter() -> void:
	_view.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR if smooth_filter \
		else CanvasItem.TEXTURE_FILTER_NEAREST


func _on_files_dropped(files: PackedStringArray) -> void:
	for f in files:
		if DirAccess.dir_exists_absolute(f) or f.get_extension().to_lower() in ["jyvw", "stsp", "jyvwlist"]:
			open(f)
			return
	for f in files:
		if f.get_extension().to_lower() == "ogg" and file != null:      # sound for what is playing
			_sound.open({"high": f})
			return
