class_name JyvwFilm
extends RefCounted
## A folder (or .jyvwlist) played scene by scene. Opening it reads only the start of each
## file, for its length, so a long film opens at once. The scenes themselves load in
## background threads: the one playing first, then the next few in the direction of play.
## Scenes that were passed stay in memory for a while and are then let go of; edited ones stay.
##
## The player calls update() every frame and shows file_for(k).
##
## Each scene keeps to its own time slot, as in JyvwFile.load_folder and
## Encode/jyvenc/assemble.py: it shows from half a frame before its start to half a frame
## before the next one's.

const AHEAD_SECS := 10.0           ## how much to load ahead, at normal speed ...
const AHEAD_MIN := 2               ## ... and in scenes, at least and at most
const AHEAD_MAX := 12
const KEEP_BYTES := 512 << 20      ## let go of passed scenes above this much memory
const BLOB_BYTES := 88             ## about what a loaded blob takes in memory
const BINS := 600                  ## steps in the timeline's graph

var path := ""
var error := ""
var scenes: Array = []             ## [{label, path, versions, start, length, half, count, sound_start}]
var duration := 0.0
var level := 100                   ## version to play, see JyvwFile.pick_version
var colour := "mixed"
var hist := PackedInt32Array()     ## live blobs over the film, 0 where no scene has been loaded yet

var _loaded := {}                  ## scene -> {file path: {file, used, first, live}}
var _paths := {}                   ## scene -> the file it should play (see _wanted_path)
var _threads := {}                 ## file path -> Thread
var _failed := {}                  ## file path -> what was wrong
var _messages: Array[String] = []  ## problems the player hasn't shown yet
var _clock := 0                    ## update() calls so far, for what was used last
var _max_threads := clampi(OS.get_processor_count() - 2, 1, 3)
var _closed := false


## Read which files there are and how long each one is. Quick; can run in a thread.
static func open(dir: String, entries: Array) -> JyvwFilm:
	var t_begin := Time.get_ticks_msec()
	var film := JyvwFilm.new()
	film.path = dir
	film.hist.resize(BINS)
	var t := 0.0
	var blobs := 0
	for e in entries:
		var versions: Dictionary = e.versions
		var h := {}
		for lv in [100] + versions.keys():         # the original if it's there, else any version
			for file_path in versions.get(lv, {}).values():
				if h.is_empty() or h.has("error"):
					h = JyvwFile.read_header(file_path)
		if h.has("error"):
			film._messages.append("Skipped %s: %s" % [e.label, h.error])
			push_warning("[jyvw] skipped %s: %s" % [e.label, h.error])
			continue
		film.scenes.append({"label": e.label, "path": e.path, "versions": versions, "start": t,
			"length": h.duration, "half": 0.5 / maxf(h.fps, 1e-6) if h.duration > 0.0 else 0.0, "count": h.count,
			"sound_start": e.get("sound_start", t)})
		t += h.duration
		blobs += h.count
	film.duration = t
	if film.scenes.is_empty():
		film.error = "%s has no .jyvw files to play" % dir
	else:
		print("[jyvw] %s: %d scenes, %.2fs, %d blobs, opened in %d ms" %
			[dir, film.scenes.size(), t, blobs, Time.get_ticks_msec() - t_begin])
	return film


## The scene that shows at film time t.
func scene_at(t: float) -> int:
	var lo := 0
	var hi := scenes.size() - 1
	while lo < hi:
		var mid := (lo + hi + 1) >> 1
		if scenes[mid].start - scenes[mid].half <= t + 1e-9:
			lo = mid
		else:
			hi = mid - 1
	return lo


## Film time to draw at for playback time t: never past the middle of the last frame
## (see JyvwFile.slice_time).
func clamp_time(t: float) -> float:
	return clampf(t, 0.0, maxf(duration - scenes.back().half, 0.0))


## Time inside scene k at film time t. Its first half frame is before 0.
func local_time(k: int, t: float) -> float:
	var s: Dictionary = scenes[k]
	return clampf(t - s.start, -s.half, maxf(s.length - s.half, 0.0))


## Play these versions from now on; the scenes load again as they are needed.
func set_version(new_level: int, new_colour: String) -> void:
	level = new_level
	colour = new_colour
	_paths.clear()
	hist.fill(0)
	for k in _loaded:
		if _loaded[k].has(_wanted_path(k)):
			_add_to_hist(_loaded[k][_wanted_path(k)])


## The file scene k should play: the asked version, or another one if that can't be read.
## "" if none can.
func _wanted_path(k: int) -> String:
	if not _paths.has(k):
		var versions: Dictionary = scenes[k].versions
		var choice := JyvwFile.pick_version(versions, level, colour)
		for lv in versions:
			for p in versions[lv].values():
				if _failed.has(choice):
					choice = p
		_paths[k] = "" if _failed.has(choice) else choice
	return _paths[k]


func is_broken(k: int) -> bool:
	return _wanted_path(k).is_empty()


static func is_edited(f: JyvwFile) -> bool:
	return not f.deleted.is_empty() or f.edit_count() > 0


## What there is to show for scene k now: the wanted version, or while that loads another
## one of the same scene, or null. A scene with edits stays in the version that was edited.
func file_for(k: int) -> JyvwFile:
	if not _loaded.has(k):
		return null
	var best := {}
	for p in _loaded[k]:
		var e: Dictionary = _loaded[k][p]
		if is_edited(e.file):
			return e.file
		if best.is_empty() or e.used > best.used:
			best = e
	return _loaded[k].get(_wanted_path(k), best).file


## Is scene k showing, or ready to show, in the version asked for?
func is_ready(k: int) -> bool:
	var f := file_for(k)
	return f != null and (f.path == _wanted_path(k) or is_edited(f))


## The next scene after k in direction dir that can be played (k itself if it's the only one
## and the film goes round), or -1.
func next_scene(k: int, dir: int, around: bool) -> int:
	for i in range(1, scenes.size() + 1):
		var j := k + i * dir
		if not around and (j < 0 or j >= scenes.size()):
			return -1
		j = posmod(j, scenes.size())
		if not is_broken(j):
			return j
	return -1


## Scenes to have in memory while scene k plays, most urgent first.
func _window(k: int, speed: float, around: bool) -> Array[int]:
	var out: Array[int] = [k]
	var dir := -1 if speed < 0.0 else 1
	var secs := 0.0
	var bytes: int = scenes[k].count * BLOB_BYTES
	var j := k
	while out.size() <= AHEAD_MAX:
		if out.size() > AHEAD_MIN and secs >= AHEAD_SECS * maxf(1.0, absf(speed)):
			break
		j = next_scene(j, dir, around)
		if j < 0 or out.has(j):
			break
		bytes += scenes[j].count * BLOB_BYTES
		if out.size() > 1 and bytes > KEEP_BYTES:       # always the next one, however big
			break
		out.append(j)
		secs += scenes[j].length
	var back := next_scene(k, -dir, around)                # for stepping back over a cut
	if back >= 0 and not out.has(back):
		out.append(back)
	return out


## Call every frame with the scene to show: starts loading what is missing and lets go of
## what isn't needed.
func update(k: int, speed: float, around: bool) -> void:
	_clock += 1
	var window := _window(k, speed, around)
	for i in window.size():
		var f := file_for(window[i])
		if f != null:
			_loaded[window[i]][f.path].used = _clock
		if is_ready(window[i]) or is_broken(window[i]):
			continue
		var want := _wanted_path(window[i])
		# one more thread for the scene to show, so it never waits for the ones after it
		if not _threads.has(want) and _threads.size() < _max_threads + (1 if i == 0 else 0):
			_start(want, window[i])


func _start(file_path: String, k: int) -> void:
	var thread := Thread.new()
	_threads[file_path] = thread
	var a: float = scenes[k].start / maxf(duration, 1e-6) * BINS
	var b: float = (scenes[k].start + scenes[k].length) / maxf(duration, 1e-6) * BINS
	var first := clampi(int(a), 0, BINS - 1)
	var last := clampi(ceili(b) - 1, first, BINS - 1)
	thread.start(func():
		var f := JyvwFile.load_file(file_path)
		var live := f.live_histogram(last - first + 1) if f.is_valid() else PackedInt32Array()
		_done.call_deferred(f, file_path, k, first, live))


func _done(f: JyvwFile, file_path: String, k: int, first: int, live: PackedInt32Array) -> void:
	if _threads.has(file_path):
		_threads[file_path].wait_to_finish()
		_threads.erase(file_path)
	if _closed:
		return
	if not f.is_valid():
		_failed[file_path] = f.error if not f.error.is_empty() else "no blobs in it"
		_paths.clear()
		_messages.append("Can't play %s: %s" % [file_path.get_file(), _failed[file_path]])
		return
	if not _loaded.has(k):
		_loaded[k] = {}
	_loaded[k][file_path] = {"file": f, "used": _clock, "first": first, "live": live}
	if file_path == _wanted_path(k):
		_add_to_hist(_loaded[k][file_path])
	_trim()


func _add_to_hist(e: Dictionary) -> void:
	for i in e.live.size():
		hist[e.first + i] = maxi(hist[e.first + i], e.live[i])


## Let go of the files used longest ago while there is too much in memory. What the last
## update() asked for and what has edits stays.
func _trim() -> void:
	var bytes := 0
	var old: Array = []
	for k in _loaded:
		for p in _loaded[k]:
			var e: Dictionary = _loaded[k][p]
			bytes += e.file.count * BLOB_BYTES
			if e.used < _clock and not is_edited(e.file):
				old.append([e.used, k, p])
	old.sort_custom(func(a, b): return a[0] < b[0])
	for o in old:
		if bytes <= KEEP_BYTES:
			return
		bytes -= _loaded[o[1]][o[2]].file.count * BLOB_BYTES
		_loaded[o[1]].erase(o[2])
		if _loaded[o[1]].is_empty():
			_loaded.erase(o[1])


## The numbers (from 0) of the scenes with edits.
func edited_scenes() -> Array[int]:
	var out: Array[int] = []
	for k in _loaded:
		if _loaded[k].values().any(func(e): return is_edited(e.file)):
			out.append(k)
	out.sort()
	return out


## The next problem to tell about, or "".
func take_message() -> String:
	return "" if _messages.is_empty() else _messages.pop_front()


## Are threads still loading? A closed film has to be kept until they are done.
func is_loading() -> bool:
	return not _threads.is_empty()


## Let go of everything. wait: also wait for the threads (when the program ends).
func close(wait := false) -> void:
	_closed = true
	_loaded.clear()
	if wait:
		for p in _threads:
			_threads[p].wait_to_finish()
		_threads.clear()
