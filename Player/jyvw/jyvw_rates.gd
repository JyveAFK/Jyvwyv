class_name JyvwRates
extends PanelContainer
## Data rates (key 2): what the version on screen costs, next to every other version of it.
## Sizes are the files' own and rates are at normal speed, whatever the playback speed, so
## settings can be compared. Only "now" is an estimate: a scene is loaded whole, so each
## blob's equal share of its file is spread over the time the blob is on screen.

const BIN_SECS := 0.25             ## steps of the "now" figure ...
const BINS_MAX := 40000            ## ... longer ones in very long files
const REFRESH_SECS := 0.25

var player: JyvwPlayer
var _text: RichTextLabel
var _table: RichTextLabel
var _timer := 0.0
var _sizes := {}                   ## file path -> bytes, of every version there is
var _measured_for := 0             ## the film or file _sizes was made for (its instance id)
var _size_task := -1
var _curve_task := -1
var _curve_for: JyvwFile
var _totals := {}                  ## [level, colour setting] -> bytes of the whole film
var _picked := []                  ## version asked for, as JyvwPlayer.version_key
var _left := []                    ## the one before it
var _opened := ""                  ## what _picked and _left belong to


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	add_theme_stylebox_override("panel", backdrop())
	var row := HBoxContainer.new()
	row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_theme_constant_override("separation", 28)
	add_child(row)
	_text = text_box()
	_table = text_box()
	row.add_child(_text)
	row.add_child(_table)


## The dark background of the readout and the key list.
static func backdrop() -> StyleBoxFlat:
	var box := StyleBoxFlat.new()
	box.bg_color = Color(0.03, 0.04, 0.06, 0.78)
	box.set_corner_radius_all(6)
	box.set_content_margin_all(10)
	return box


static func text_box() -> RichTextLabel:
	var t := RichTextLabel.new()
	t.bbcode_enabled = true
	t.fit_content = true
	t.autowrap_mode = TextServer.AUTOWRAP_OFF
	t.scroll_active = false
	t.mouse_filter = Control.MOUSE_FILTER_IGNORE
	t.add_theme_font_size_override("normal_font_size", 14)
	t.add_theme_font_size_override("bold_font_size", 14)
	t.add_theme_constant_override("table_h_separation", 14)
	t.add_theme_constant_override("table_v_separation", 1)
	return t


static func rate_text(bits: float) -> String:
	return "%.2f Mb/s" % (bits / 1e6) if bits >= 999500.0 else "%d kb/s" % roundi(bits / 1e3)


static func size_text(bytes: float) -> String:
	if bytes >= 1 << 30:
		return "%.2f GB" % (bytes / (1 << 30))
	return "%.2f MB" % (bytes / (1 << 20)) if bytes >= 1 << 20 else "%.1f KB" % (bytes / 1024.0)


## Call every frame, also while hidden: it keeps track of the version that was left.
func update(delta: float) -> void:
	var file := player.file
	if _opened != player.jyvw_path:
		_opened = player.jyvw_path
		_picked = []
		_left = []
	var now: Array = player.version_key(player.level, player.level_colour)
	if now != _picked:
		_left = _picked
		_picked = now
		_timer = 0.0
	visible = player.show_rates
	if not visible:
		_measured_for = 0          # measure again next time: files may have been added
		return
	var what := player.film.get_instance_id() if player.film != null else file.get_instance_id()
	if _size_task < 0 and _measured_for != what:
		_measured_for = what
		_measure()
	if _curve_task < 0 and file.data_rates.is_empty() and file.duration > 0.0:
		_make_curve(file)
	_timer -= delta
	if _timer <= 0.0:
		_timer = REFRESH_SECS
		_write()


## The versions of scene k of the film, or of the single file: level -> {colour setting: path}.
func _versions(k: int) -> Dictionary:
	return player.film.scenes[k].versions if player.film != null else player._dicVersions


## Get the size of every version, in the background (a film can have thousands of files).
func _measure() -> void:
	var paths: Array[String] = []
	for k in player.film.scenes.size() if player.film != null else 1:
		for files in _versions(k).values():
			paths.append_array(files.values())
	_size_task = WorkerThreadPool.add_task(func():
		var out := {}
		for p in paths:
			var fa := FileAccess.open(p, FileAccess.READ)
			if fa != null:
				out[p] = fa.get_length()
		_measured.call_deferred(out))


func _measured(sizes: Dictionary) -> void:
	WorkerThreadPool.wait_for_task_completion(_size_task)
	_size_task = -1
	_sizes = sizes
	_totals = {}
	_timer = 0.0


func _make_curve(file: JyvwFile) -> void:
	_curve_for = file
	# copies: the blobs can be edited meanwhile
	var n := file.count
	var times := file.gpu_bytes.slice(0, n * 12).to_float32_array()
	var spread := file.log_st_bytes()
	var half_floats := file.compact
	var period := file.duration if file.loop else 0.0
	var length := file.duration
	var bytes := file.file_bytes
	_curve_task = WorkerThreadPool.add_task(func():
		_curve_made.call_deferred(rate_curve(times, spread, half_floats, length, period > 0.0, bytes)))


func _curve_made(curve: PackedFloat32Array) -> void:
	WorkerThreadPool.wait_for_task_completion(_curve_task)
	_curve_task = -1
	_curve_for.data_rates = curve
	_curve_for = null
	_timer = 0.0


## Bits per second over the length of a file, in equal steps. Each blob counts the same and
## is spread evenly over the time it shows, so the average is the file's own rate.
## times: all start times, all end times, all peak times. spread: log of each blob's sigma.
static func rate_curve(times: PackedFloat32Array, spread: PackedByteArray, half_floats: bool,
		length: float, loops: bool, bytes: int) -> PackedFloat32Array:
	@warning_ignore("integer_division")
	var n := times.size() / 3
	var bins := clampi(ceili(length / BIN_SECS), 1, BINS_MAX)
	var step := length / bins
	var part := PackedFloat64Array()        # blobs that fill only part of a step
	var change := PackedFloat64Array()      # where whole steps start and stop counting one
	part.resize(bins)
	change.resize(bins + 1)
	var total := 0.0
	for i in n:
		var reach := 3.0 * exp(spread.decode_half(i * 2) if half_floats else spread.decode_float(i * 4))
		var peak := times[2 * n + i]
		var spans: Array[Vector2] = []
		if loops:
			reach = minf(reach, length * 0.5)
			var from := fposmod(peak - reach, length)
			var to := from + 2.0 * reach
			spans.append(Vector2(from, minf(to, length)))
			if to > length:
				spans.append(Vector2(0.0, to - length))
		else:
			spans.append(Vector2(maxf(maxf(times[i], peak - reach), 0.0), minf(minf(times[n + i], peak + reach), length)))
		var shows := 0.0
		for s in spans:
			shows += maxf(s.y - s.x, 0.0)
		if shows <= 0.0:
			continue
		total += 1.0
		for s in spans:
			if s.y <= s.x:
				continue
			var a := s.x / step
			var b := s.y / step
			var per_step := step / shows
			var first := mini(int(a), bins - 1)
			var last := mini(int(b), bins - 1)
			if first == last:
				part[first] += (b - a) * per_step
			else:
				part[first] += (first + 1 - a) * per_step
				part[last] += (b - last) * per_step
				change[first + 1] += per_step
				change[last] -= per_step
	var out := PackedFloat32Array()
	out.resize(bins)
	var whole := 0.0
	var scale_by := bytes * 8.0 / maxf(total, 1.0) / step
	for b in bins:
		whole += change[b]
		out[b] = (whole + part[b]) * scale_by
	return out


func _film_bytes(version: Array) -> int:
	if not _totals.has(version):
		var sum := 0
		for s in player.film.scenes:
			sum += _sizes.get(JyvwFile.pick_version(s.versions, version[0], version[1]), 0)
		_totals[version] = sum
	return _totals[version]


func _write() -> void:
	var file := player.file
	var film := player.film
	var shown: Array = player.version_key(player._intShown, player._strShown)
	var k := player.scene_shown
	var versions := _versions(k)
	var bytes := file.file_bytes
	var name_of := func(v: Array) -> String: return player.version_name(v[0], v[1])
	var rows: Array = []
	var now := "..."
	if not file.data_rates.is_empty():
		var bin := clampi(int(player._slice / file.duration * file.data_rates.size()), 0, file.data_rates.size() - 1)
		now = "~" + rate_text(file.data_rates[bin])
	var still := file.duration <= 0.0
	if not still:
		rows.append(["Video now", now, "", ""])
	var changed := ""
	if not _left.is_empty() and not versions.is_empty():
		var other := JyvwFile.pick_version(versions, _left[0], _left[1])
		if _sizes.has(other) and other != file.path:
			var more: float = bytes - _sizes[other]
			var amount := size_text(absf(more)) if still else rate_text(absf(more) * 8.0 / file.duration)
			changed = "%s %s from %s" % ["up" if more >= 0.0 else "down", amount, name_of.call(_left)]
	var label := "This scene" if film != null else "Whole folder" if not file.segments.is_empty() else "Whole file"
	rows.append([label, "" if still else rate_text(bytes * 8.0 / file.duration), size_text(bytes), changed])
	if film != null and film.duration > 0.0:
		if _sizes.is_empty():
			rows.append(["Whole film", "...", "", ""])
		else:
			var all := _film_bytes(_picked)
			var notes := PackedStringArray()
			if _picked != shown:
				notes.append("at " + name_of.call(_picked))
			if _picked[0] < 100:
				notes.append("full: " + size_text(_film_bytes([100, ""])))
			rows.append(["Whole film", rate_text(all * 8.0 / film.duration), size_text(all), ", ".join(notes)])
	var sound: Dictionary = player._sound.info()
	if not sound.is_empty():
		rows.append(["Sound" + (", low" if sound.low else ""), rate_text(sound.bytes * 8.0 / sound.length),
			size_text(sound.bytes), "off" if not player.sound_on else ""])
	var head: String = name_of.call(shown) + (", auto" if player.auto_level and player._levels.size() > 1 else "")
	_put(_text, "[b]%s[/b]\n%s\n[color=#9aa4b5]%s[/color]" % [head, _as_table(rows, -1),
		"Size of the picture only" if still else "At normal speed. ~ is an estimate."])

	# every version of this scene, biggest level first
	rows = []
	var at := -1
	var original: int = _sizes.get(JyvwFile.pick_version(versions, 100, ""), 0) if versions.has(100) else 0
	var levels: Array = versions.keys()
	levels.sort()
	levels.reverse()
	for lv in levels:
		for c in [""] + JyvwFile.COLOURS:
			if not versions[lv].has(c) or not _sizes.has(versions[lv][c]):
				continue
			var size_now: int = _sizes[versions[lv][c]]
			if versions[lv][c] == file.path:
				at = rows.size()
			rows.append([player.version_name(lv, c if c != "" else "mixed"),
				"" if still else rate_text(size_now * 8.0 / file.duration), size_text(size_now),
				"%.0f%%" % (100.0 * size_now / original) if original > 0 else ""])
	_table.visible = rows.size() > 1
	if _table.visible:
		_put(_table, "[b]Versions of this %s[/b]\n%s" % ["scene" if film != null else "file", _as_table(rows, at)])


## Rows of four cells as BBCode, row `at` highlighted.
func _as_table(rows: Array, at: int) -> String:
	var out := "[table=4]"
	for i in rows.size():
		for c in 4:
			var cell: String = rows[i][c]
			if c == 1 or c == 2:
				cell = "[right]%s[/right]" % cell
			out += "[cell%s]%s[/cell]" % [" bg=#3446c9" if i == at else "", cell]
	return out + "[/table]"


func _put(box: RichTextLabel, bbcode: String) -> void:
	if box.text != bbcode:
		box.text = bbcode


func _exit_tree() -> void:
	for task in [_size_task, _curve_task]:
		if task >= 0:
			WorkerThreadPool.wait_for_task_completion(task)
	_size_task = -1
	_curve_task = -1
