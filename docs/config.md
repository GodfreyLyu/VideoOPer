# Configuration: `videooper.json`

It sits at the top of a video project, and the tools find the project by it. Only write the items you want to change, the rest use their defaults. A misspelled item stops the tool instead of being ignored.

## Basics

| Item | Default | Meaning |
| --- | --- | --- |
| `project` | empty | Project name, only a label |
| `size` | `[720, 1280]` | Size of the finished film. 9:16, both sides divisible by 4, for example `[1080, 1920]` |
| `fps` | `60` | Used when the timeline gives no frame rate |
| `episode_pattern` | `[A-Za-z]+\d+` | How episode folders are named, as a regular expression |
| `font` | found automatically | Font file for text on sheets and comparison videos. Set it if your names use a script that the default font does not cover |
| `loudness_range` | `[-21, -14]` | Warns when the overall loudness of the dialogue (LUFS) is outside this range |
| `records` | `manifest.json`, `Handoff.md`, `archive` | Records written while packing: `manifest` is the file list, `handoff` the handoff record, `archive` the folder for old versions |

Environment variables: `VIDEOOPER_ROOT` sets the project folder, `FF` the FFmpeg program, `FONT` the font, `PY` the Python program, `VIDEOOPER_PEOPLE_CACHE` the folder where the clip check keeps what Apple Vision found.

## The lead's face: `face`

| Item | Default | Meaning |
| --- | --- | --- |
| `name` | `Lead` | Name used in reports |
| `refs` | empty | Reference portraits, at least one. The first is shown on the sheets. The similarity is the highest one among all of them |
| `bank` | empty | Folder of the angle bank, made by `check_face.py --make-bank`. Without it, side views and lowered heads cannot be compared |
| `expect` | empty | What a person should confirm, for example "does the lead look about 30" |
| `like`, `unlike` | `0.93`, `0.90` | Front views below `like` need a close look, below `unlike` it is probably another face |
| `same_angle` | `0.86` | Threshold for side views and lowered heads |
| `mark` | `2.8` | Threshold for dark cheek lines while speaking |
| `identity.detector`, `identity.recognizer` | empty | The YuNet face detector and the SFace face recognizer, `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo). A path in the project or an absolute path. Without them the identity check is skipped and the report says so |
| `identity.same` | `0.363` | SFace similarity below which it is probably another person. It is the threshold OpenCV gives for SFace |
| `identity.least_score`, `identity.smallest_face` | `0.9`, `80` | Faces that YuNet is less sure of, or that are narrower than this many pixels, are left out of the identity check. `0.9` is the usual YuNet setting, and SFace works on faces of 112 pixels |
| `identity.drop`, `identity.decline` | `0.15`, `0.10` | How far the SFace similarity to the start of the clip may fall within a few frames (a sudden change) or slowly over the clip (drift) |
| `skin.smooth`, `skin.rough` | `0.6`, `1.6` | Skin texture against the source at the same moments. Below `smooth` the skin may look waxy, above `rough` it shows more lines or noise |

The `identity` and `skin` thresholds have not been calibrated on real clips yet. Look at a few clips before you trust them.

## Color match: `color_match`

```json
"color_match": {
  "patches": {"wall": [600, 60, 704, 300], "desk": [80, 1100, 640, 1260]},
  "accent": {"name": "towel", "hue": [18, 26, 45, 51], "y": [0.56, 0.6, 0.78, 0.8]}
}
```

- `patches`: at least one, two are steadier. Choose neutral background that is always visible and that nobody covers. Written as `[left, top, right, bottom]` in a 720×1280 frame, whatever the size of the film. Pictures of another shape are fitted into it with black bars.
- `accent`: optional. One object whose color must stay the same. `hue` takes four rising numbers: starts, fully in, fully in until, ends. Hue here is the angle between blue difference and red difference. Mustard yellow is about 30 to 40, skin about 50 to 75. `y` gives the vertical range in the same way, with 0 at the top and 1 at the bottom. If hands often cover the upper part of the object, use `measure_from` to set the height below which it is measured.
- `skin`: how far skin brightness follows the reference. Default `0.5`, `0` leaves it alone.
- `brightness`: how far brightness follows the reference. Default `1.0`.

If the camera or the set changes, write other values under `color_match` in the `film.json` of that film. They apply to that film only.

## Clip check thresholds: `qc`

| Item | Default | Meaning |
| --- | --- | --- |
| `lag_s` | `0.10` | Motion that is early or late by more seconds than this is suspect |
| `position_px` | `[40, 60]` | Horizontal and vertical distance in pixels at which a hand is in a different place, at a width of 720 |
| `drift_px` | `35` | How far the offset may differ between start and end |
| `scale` | `0.20` | Difference in size at which the person counts as different |
| `flash` | `1.2` | Jump in background brightness, in levels, that counts as a flash |
| `jump`, `pop` | `2.6`, `2.8` | How many times the usual change between two frames, or in one small cell, is suspect. Lower is more sensitive |
| `lips_seen` | `0.5` | Share of the time in which a mouth must be found in the source and the clip at the same moments before the opening and closing of the mouth are compared |
| `lips_match` | `0.5` | Below this correlation the mouth moves differently from the source |
| `lips_lag_s` | `0.10` | A mouth that opens and closes earlier or later than in the source by more seconds than this is suspect |

## Version comparison: `versions`

| Item | Default | Meaning |
| --- | --- | --- |
| `encoded_difference` | `12` | For videos and JPEG pictures: a block of 16 pixels counts as changed when it differs by more than this many levels on average. Lossless pictures always have to be identical. `export_silent_film.py` uses the same limit for every frame against its picture |

## Body follow check: `follow`

| Item | Default | Meaning |
| --- | --- | --- |
| `distance_px` | `7` | Largest distance in pixels between a part of the body and the source, for a film 720 wide. It grows with the width of the film |
| `predicted_px` | `20` | The same for parts predicted from another area of the source, and for pairs with such a part |

## Outline check: `outline`

| Item | Default | Meaning |
| --- | --- | --- |
| `area_px` | `45` | Smallest place that is reported, in pixels of a film 720 wide. It grows with the width of the film |
| `change` | `110` | A pixel of the mask counts when it differs from the frames before and after by more than this many of 255 levels |
| `motion` | `0.7` | A place of a single frame may be motion when the outline around it changes by more than this share of its size. Lower values report fewer places as faults |

## Moving a line to the mouth: `lips`

Used by `join_film.py` for lines with `follow_mouth`. The opening of the mouth is compared with the loudness of the voice between 0.8 and 3.5 kHz in windows of 3 to 8 seconds that overlap by half, and over the whole line. The line is only moved when all of these hold, otherwise it stays in place and the report asks you to watch it.

| Item | Default | Meaning |
| --- | --- | --- |
| `least_match` | `0.3` | Correlation a window needs at its best shift, and the whole line at the chosen shift |
| `second_peak_ratio` | `1.5` | How many times higher the best shift must match than the next best one, so that the shift is not a guess |
| `least_windows` | `3` | How many windows must pass and agree |
| `agree_frames` | `2` | How far apart, in frames of the clip, the shifts of agreeing windows may be |
| `largest_shift_s` | `0.25` | A larger shift is not made automatically |

These thresholds have not been calibrated on real clips yet.

## Files the project zip refuses: `private`

- `names`: a file is refused when its name matches one of these regular expressions, ignoring case. The default covers `.mov`, `raw_video`, `compare`, `old_new` and `_preview.`.
- `folders`: a file is refused when it is in a folder with one of these names, wildcards allowed. The default is `source` and `QC_*`.

A file with exactly the same content as the source footage is refused whatever its name. Your own values replace the defaults, so repeat the ones you still need.
