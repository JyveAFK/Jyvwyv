class_name JyvwSound
extends Node
## The soundtrack of what is playing: one file for the whole clip or film, in its own time, and
## a low mono one beside it (written by Encode/jyvenc/sound.py). The picture follows the sound: the player asks
## advance() how far to move on each frame, which is a touch more or less than the clock says
## when the two drift apart. The sound itself only jumps when the position does.
##
## It keeps its pitch at other speeds, and is silent outside min_speed .. max_speed.

const BUS := "JyvwSound"
## What Godot can load while running. When it can load Opus too: add "opus" here and load it in
## _start(). The encoder already writes those files, and lists them before the low Vorbis ones.
const CODECS := ["vorbis"]
const FILES := [[".ogg", "high", "vorbis"], ["_low.opus", "low", "opus"], ["_low.ogg", "low", "vorbis"]]
const FFT := 2048
const OVERSAMPLING := 4

var volume := 1.0:
	set(v):
		volume = clampf(v, 0.0, 1.0)
		_set_volume()
var on := true:
	set(v):
		on = v
		_set_volume()
var min_speed := 0.8
var max_speed := 1.2
var low := false:                  ## play the low mono file, when there is one
	set(v):
		if v != low:
			low = v
			_pick()
var files := {}                    ## the files there are, see find()
var path := ""                     ## the file that plays or is loading, "" = none
var error := ""

var _out := AudioStreamPlayer.new()
var _thread: Thread
var _loading_path := ""
var _length := 0.0
var _sized := ""                   ## the file _bytes is the size of
var _bytes := 0
var _synced := false               ## playing from the right place
var _shift := 0.0                  ## where the sound is relative to the clip's time
var _settle := 0.0                 ## seconds until its position can be relied on
var _latency := 0.0
var _pitch: AudioEffectPitchShift


## The sound files for a .jyvw, a .jyvwlist or a folder: {"high": path, "low": path}, with only
## those that are there and can be played.
static func find(what: String) -> Dictionary:
	if what.is_empty():
		return {}
	if DirAccess.dir_exists_absolute(what):
		var man = _json(what.path_join("manifest.json"))
		if man.has("sound"):
			return _named(man.sound, what)
		var own := _beside(what.path_join(what.simplify_path().get_file()))
		if not own.is_empty():
			return own
		# the folder was renamed: its only .ogg, unless that belongs to one of its clips
		var oggs := Array(DirAccess.get_files_at(what)).filter(func(f): return f.get_extension().to_lower() == "ogg" and not f.ends_with("_low.ogg"))
		if oggs.size() == 1 and (FileAccess.file_exists(what.path_join("scenes.json"))
				or not FileAccess.file_exists(what.path_join(oggs[0].get_basename() + ".jyvw"))):
			return _beside(what.path_join(oggs[0]).get_basename())
		return {}
	if what.get_extension().to_lower() == "jyvwlist":
		var list = _json(what)
		if list.has("sound"):
			return _named(list.sound, what.get_base_dir())
		return _beside(what.get_basename())
	return _beside(what.get_base_dir().path_join(JyvwFile.original_name(what.get_file()).get_basename()))


## The files a list or manifest names: [{file, level, codec}], or just the name of one.
static func _named(sound, dir: String) -> Dictionary:
	var out := {}
	for e in sound if sound is Array else [{"file": str(sound), "level": "high", "codec": "vorbis"}]:
		var p := dir.path_join(str(e.file))
		if CODECS.has(e.codec) and not out.has(e.level) and FileAccess.file_exists(p):
			out[e.level] = p
	return out


## The files next to a clip or film. base: its path without the ending.
static func _beside(base: String) -> Dictionary:
	return _named(FILES.map(func(f): return {"file": base.get_file() + f[0], "level": f[1], "codec": f[2]}),
		base.get_base_dir())


static func _json(file_path: String) -> Dictionary:
	if not FileAccess.file_exists(file_path):
		return {}
	var d = JSON.parse_string(FileAccess.get_file_as_string(file_path))
	return d if typeof(d) == TYPE_DICTIONARY else {}


func _ready() -> void:
	# a bus of its own, so other sounds of a project are left alone
	var bus := AudioServer.get_bus_index(BUS)
	if bus < 0:
		bus = AudioServer.bus_count
		AudioServer.add_bus(bus)
		AudioServer.set_bus_name(bus, BUS)
		_pitch = AudioEffectPitchShift.new()
		_pitch.fft_size = AudioEffectPitchShift.FFT_SIZE_2048
		_pitch.oversampling = OVERSAMPLING
		AudioServer.add_bus_effect(bus, _pitch)
		AudioServer.set_bus_effect_enabled(bus, 0, false)
	else:
		_pitch = AudioServer.get_bus_effect(bus, 0)
	_out.bus = BUS
	add_child(_out)
	_set_volume()


## Load another sound in the background. what: see find(), {} = none.
func open(what: Dictionary) -> void:
	_out.stop()
	_out.stream = null
	_synced = false
	files = what
	path = ""
	error = ""
	_pick()


func has_both() -> bool:
	return files.has("high") and files.has("low")


## Load the file for the level that is wanted. What plays now goes on until it is there.
func _pick() -> void:
	var want: String = files.get("low" if low else "high", "")
	if want.is_empty() and not files.is_empty():
		want = files.values()[0]
	if want != path:
		path = want
		_start()


func _start() -> void:
	if _thread != null or path.is_empty():
		return
	_loading_path = path
	var p := path
	_thread = Thread.new()
	_thread.start(func(): _loaded.call_deferred(AudioStreamOggVorbis.load_from_file(p)))


func _loaded(stream: AudioStreamOggVorbis) -> void:
	if _thread == null:
		return
	_thread.wait_to_finish()
	_thread = null
	if _loading_path != path:          # another one was opened meanwhile
		_start()
		return
	if stream == null or stream.get_length() <= 0.0:
		error = "can't play %s (it has to be Ogg Vorbis)" % path.get_file()
		files = {} if files.size() < 2 else files.duplicate()
		files.erase(files.find_key(path))
		path = ""
		if not files.is_empty():
			_pick()                    # the other one
		return
	stream.loop = false
	_length = stream.get_length()
	_out.stream = stream               # this stops the one before
	_out.stream_paused = false
	_synced = false


## What is playing: {bytes, length, low}, or {} without sound.
func info() -> Dictionary:
	if _out.stream == null or _length <= 0.0:
		return {}
	if _sized != _loading_path:
		_sized = _loading_path
		var fa := FileAccess.open(_sized, FileAccess.READ)
		_bytes = fa.get_length() if fa != null else 0
	return {"bytes": _bytes, "length": _length, "low": _loading_path == files.get("low", "")}


func is_ready() -> bool:
	return _out.stream != null


func in_range(speed: float) -> bool:
	return speed >= min_speed - 1e-3 and speed <= max_speed + 1e-3


## The position was changed: start again from the new one.
func jumped() -> void:
	_synced = false


## The picture stands still.
func pause() -> void:
	if _out.playing and not _out.stream_paused:
		_out.stream_paused = true


## How many seconds of the clip to move on after `delta` seconds. time: the clip's, at: the
## same moment in the sound.
func advance(delta: float, speed: float, time: float, at: float) -> float:
	var step := delta * speed
	if _out.stream == null:
		return step
	if not in_range(speed) or at < 0.0 or at >= _length - 0.05:
		if _out.playing or _out.stream_paused:
			_out.stop()
		_synced = false
		return step
	if absf(at - time - _shift) > 0.02:        # over a scene that isn't there
		_synced = false
	_shift = at - time
	if not is_equal_approx(_out.pitch_scale, speed):
		_out.pitch_scale = speed
		var shift := not is_equal_approx(speed, 1.0)
		if shift:
			_pitch.pitch_scale = 1.0 / speed
		AudioServer.set_bus_effect_enabled(AudioServer.get_bus_index(BUS), 0, shift)
		_settle = 0.2
	if not _synced:
		_synced = true
		_out.stream_paused = false
		_out.play(at)
		_latency = AudioServer.get_output_latency()
		_settle = 0.2
	elif _out.stream_paused:
		_out.stream_paused = false
		_settle = 0.2
	if _settle > 0.0 or not _out.playing:      # its clock needs a moment to get going
		_settle -= delta
		return step
	var heard := _out.get_playback_position() + (AudioServer.get_time_since_last_mix() - _latency) * speed
	if not is_equal_approx(speed, 1.0):
		@warning_ignore("integer_division")
		heard -= float(FFT - FFT / OVERSAMPLING) / AudioServer.get_mix_rate() * speed
	var off := heard - at
	if absf(off) > 0.25:                       # the picture was held up: catch up
		return step + off
	return step + clampf(off * minf(1.0, 4.0 * delta), -0.5 * step, 0.5 * step)


func _set_volume() -> void:
	_out.volume_db = linear_to_db(volume) if on and volume > 0.0 else -80.0


func _exit_tree() -> void:
	if _thread != null:
		_thread.wait_to_finish()
		_thread = null
