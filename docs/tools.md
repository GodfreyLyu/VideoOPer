# Tools

`tools/` in the commands below means the `tools` folder of this repository. Each tool looks for `videooper.json` in the folders above the file you name, so you can run it from anywhere. No tool overwrites a result: a second run starts a new folder.

## 1. Clip check: `check_clip.py`

Run it once for every clip that comes back. A clip of a few seconds takes about 10 to 20 seconds.

```bash
python3 tools/check_clip.py EP01/Phase4/raw/S01.mp4 EP01/source/original.mov --from 37 --to 44
```

- If the source is already trimmed to the same stretch, leave out `--from` and `--to`.
- For a shot without source footage, use `--no-source` in place of the source file.
- `--match approved.mp4@0.3` also compares the size, position and brightness of the background with an approved clip. Useful before joining two clips.
- `--face-ref image` uses another face reference, `--face-ref none` uses none.
- `--hands left,top,right,bottom` sets the area of the hands by hand when it is not found automatically.
- Models often return a few frames less than the source. By default the clip is stretched to the length of the source before comparing. Add `--no-stretch` to turn that off. Hands and person are then compared at the original speed, up to the end of the shorter one.

Results go to `review/QC_<clip name>/`, one level above the clip:

| File | Use |
| --- | --- |
| `report.md` | Suspect moments and figures for the whole clip, also printed when the tool runs |
| `sheet.jpg` | One picture with the suspect moments first, hands and face enlarged, next to the source and the face reference |
| `qc.json` | All numbers. Usually no need to read it |

Every frame is fitted into 720×1280, with black bars where the shape differs, and all pixel numbers refer to that size. No frames are written to disk.

**Checked automatically:** early or late motion, where both hands land, size of the person, whether the mouth opens and closes as in the source, flashes, freezes, jumps, pops in a small area, black edges, a head leaving the frame, number of hands.

**Lips.** The opening of the mouth is the gap between the middle of the upper and the lower inner lip, divided by the distance between the eyes and smoothed over a few frames, so a closed smile counts as closed. The clip check compares it with the source and reports how well the two match and how much later or earlier the clip is. It is only compared when a mouth is found in both at the same moments for at least half of the time, so shots without a face say "not compared". A mouth that hardly moves while the source speaks is suspect. It cannot tell whether the lips form the right sounds.

**Not checked:** number of fingers and fused fingers, whether contact looks real, the age and likeness of the face. It can miss a single hand in the wrong place, a hidden hand, or very small motion. Findings with "low" confidence are mostly false alarms.

### Where the thresholds come from

They were calibrated on 11 returned clips of one film and compared with the notes a person had made at the time:

| What the person found | What the tool reports |
| --- | --- |
| Usable for 4.4 s, wrong motion after that | Hands land in a different place from 4.55 s |
| Person about twice as large, motion about 0.2 s late | Person 1.49 times the size, head and shoulders about 330 px off, 0.21 s late |
| About 0.12 s late overall | 0.13 s late |
| Uneven speed in the second half, off by 0.07 to 0.16 s | 0.10 to 0.19 s early |
| Person off position at the start, does not join the previous clip | About 45 px to the right at the start, warns that start and end differ |
| About 3% smaller overall | `--match` measures 0.976 times |
| Three approved clips | Nothing suspect |

Seven faults were also added on purpose to an approved clip: a flash, a freeze, dropped frames, a local pop, an overall shift, late motion, and shrinking with black edges. The tool found all of them. Two clips had a few false alarms. Timing is accurate to about 0.02 s, so treat results close to 0.10 s as a hint.

## 2. Face check: `check_face.py`

Takes about 10 seconds. It checks one video, or one or more images. First add your reference portraits to `face.refs` in `videooper.json`.

```bash
python3 tools/check_face.py EP01/Phase3/raw/opening.mp4
python3 tools/check_face.py film.mp4 --from 4.25 --to 7.5
python3 tools/check_face.py portrait1.png portrait2.png
python3 tools/check_face.py EP01/Phase4/raw/S01.mp4 --source EP01/source/original.mov --source-from 37 --source-to 44
```

- `--source` also compares the skin texture with the source footage at the same moments. `--source-from` and `--source-to` mean the same as `--from` and `--to` of the clip check: the clip covers that stretch of the source, stretched to the length of the clip. If the source is already trimmed, leave them out.
- `--from` and `--to` still choose the part of the clip that is checked.

Results go to `review/FACE_<clip name>/`, one level above the clip. Read the report first, then look at `sheet.jpg` once. The sheet shows frames with speech, turning, looking down and the most suspect moments. Below each frame, the reference portrait is on the left and the closest angle from an approved film is on the right.

| Number | How to read it |
| --- | --- |
| Front views against the portrait | Front views only. During calibration the same face scored about 0.95, another person with similar looks 0.90 to 0.91, an anime style about 0.84 |
| Same angle | Compares side views and lowered heads with the angle bank. It only catches a change of style and cannot tell similar people apart |
| Cheek lines while speaking | Median. During calibration an approved clip scored 1.5 and one that looked too old 4.2. Light affects it, so treat it as a hint |
| Identity against the references, SFace | Median over the frames at head angles that have a reference, also per head angle: front, nearly front, turned left, turned right, looking down. Each angle is compared with the portraits and angle bank faces at that angle. An angle without such a reference is compared with all of them, shown, but not judged. Only the face inside the lead's box counts, and faces that are small or unclear are left out |
| Identity over time, SFace | Similarity of every frame to the start: the median of the first five frames with the same head angle, so that turning the head is not taken for another face. A sudden drop or a slow decline means the face drifts. Each head angle is judged on its own frames: a drop only counts between frames that follow each other without a turn in between, the decline is measured from the first to the last frames of each angle and the largest one is shown. An angle needs at least ten frames to be judged. The curves are in `face.json`, against the start and against the previous frame |
| Skin texture against the source | Fine detail on the cheeks and the forehead divided by that of the source at the same moment, as the geometric mean of two measures that are both in `face.json`: the spread of the Laplacian and the share of fine against coarse detail. 1 is the same, lower is smoother and may look waxy, higher shows more lines or noise. It needs `--source`. Frames where one face is much smaller than the other, so that it keeps less detail, are left out. In the source it is often another person, so treat it as a hint |

The front view and same angle numbers use the image features built into macOS, not a model made for recognizing people. The identity numbers use SFace, a model made for recognizing people, once you set its files in `face.identity` (see [Configuration](config.md)). Then SFace comes first in the notes, the table and the choice of the least alike frame, and the image features are a second signal. Without the files that part is skipped and the image features decide, as before. A normal score does not prove that the face is right, and a low one may only mean different light or another expression. The thresholds were calibrated on one adult male character. For another character, look at a few clips before you trust them.

**Angle bank.** Build it once, after the first episode is approved. List a few stretches of time and how many faces to take from each:

```bash
python3 tools/check_face.py film.mp4 --make-bank "4.3,7.4,12;20,30,24"
```

## 3. Color match: `match_colors.py`

It only changes color, never position, fingers or timing. It measures a few patches of background, one chosen object and the skin, then brings every clip to the same reference frame. Set the sample areas first, as described in [Configuration](config.md).

```bash
python3 tools/match_colors.py EP01/Phase5/edit/film.json
python3 tools/match_colors.py new.mp4 --ref approved.mp4@20
```

- **Whole film.** Under `color_match` in the timeline file, write `"reference": "video@seconds"` or the path of an image. Without it, the average of all clips is used. The result is in `edit/color/`. Put the path of its `color.json` into `color` in the timeline file, so that the grade is applied while joining and the picture is encoded once. If you replace a clip, run it again. The join tool checks this.
- **Single clip.** By default you only get a before and after picture. Add `--apply` to write the graded clip. Do not use such clips for a whole film, because they are encoded one extra time.
- If the report says that something may cover a patch, or that a change is above 25%, look at the picture first.
- One result so far: across nine clips, the brightness gap of the background went from 28 to 9 levels, and the hue gap of the chosen object from 4.7 to 0.5 degrees.

![Before and after the color match, drawn by the demo script](images/color_board.jpg)

## 4. Seams and joining: `join_film.py`

Joins the clips listed in one timeline file, smooths the seams, applies the grade and places the dialogue. A film of about a minute takes about 45 seconds.

`python3 tools/join_film.py --example` prints a sample and explains every item.

| Command | What it does |
| --- | --- |
| `film.json --check` | Checks that the clips are long enough and the dialogue does not overlap, lists the timeline and the lip sync results |
| `film.json --seams` | Finds the closest cut points where two clips overlap and suggests three |
| `film.json --draft --from 14 --to 19` | Makes a short preview in a few seconds, so you can try a seam again and again |
| `film.json` | The real join, written to `<episode>/<phase>/film_v01/`. The next run starts `film_v02` |

- **Reviewing.** Read the seam table in `report.md`, look at `Joins.jpg` once, then watch `Preview.mp4` at normal speed.
- **Picture.** Except for `dissolve_s`, only original frames of the clips are used, without interpolation or blending. `ease_s` moves the picture by a few pixels after a seam, at most 14 (at a width of 720). Two parts that follow the source may not dissolve into each other, because the motion would ghost.
- **Lips.** `lips` compares a line with the sound that came with the clip, since the model shaped the lips to that sound. If the clip has no sound, give the path of the original clip.
- **Following the mouth.** With `"follow_mouth": true` the tool looks at the mouth in the picture under the line with Apple Vision (macOS only) and compares its opening with the loudness of the voice. When several windows of speech clearly agree, the line is moved by at most 0.25 s before the mix, the loudness and `pack.json`. The move is listed in `report.md`, `join.json` and `Timeline.csv`. When they do not agree, the line stays where it is, is compared with the sound of the clip as with `lips`, and the report asks you to watch it. Lines with less than about 5 s of speech are never moved. `--seams` does not look at the mouth, and without Apple Vision the line stays in place with a note. The thresholds are under `lips` in [Configuration](config.md) and have not been tried on real faces yet. Still watch the lips at normal speed.
- **Not included.** Local repairs such as pasting a face, filling an edge or fixing a mouth. Repair the clip first, export it without loss, and then put it in the timeline.

![Seams side by side, drawn by the demo script](images/joins.jpg)

## 5. Packing: `pack_episode.py`

Run it once after the whole film is approved. A film of about a minute takes about 40 seconds. It neither changes nor renders the picture.

If you joined the film with `join_film.py`, use the `film_v01/pack.json` it wrote. Otherwise start from `--example`.

```bash
python3 tools/pack_episode.py EP01/Phase5/film_v01/pack.json --check
python3 tools/pack_episode.py EP01/Phase5/film_v01/pack.json --by NAME
```

- **When it stops.** Wrong picture format (it needs 720×1280 H.264 yuv420p with BT.709 colors in limited range, or no color labels), dialogue length or subtitles that do not fit, results of the same name, source footage or a comparison in the project zip, or a rebuild that differs. Fix what the message says and do not work around it.
- **Shared records.** If `manifest.json` or `Handoff.md` changed in the last 3 minutes, or someone changes them while the tool is writing, it leaves them alone and only keeps the delivered files. Once you know that no other task is writing, add the records with `--register-only`, or use `--force` from the start. Old versions are kept in `archive/`.
- **Project zip.** List every clip, script and prompt needed to make the picture again in `project_files`. The tool can only prove that the delivered files can be rebuilt from the approved picture, not that the picture itself can be made again. The zip includes `videooper.json` and the tools it needs.
- To try it out, add `--test empty_folder`. Everything goes there and the real records stay untouched.
- The comparison video differs very slightly each time it is encoded. All other videos are identical byte for byte when made again.

## How the code is organized

Every script in `tools/` starts the package that does the work:

| Script | Package | Starting point |
| --- | --- | --- |
| `check_clip.py` | `clip_check/` | `command_line.py` |
| `check_face.py` | `face_check/` | `command_line.py` |
| `match_colors.py` | `color_match/` | `command_line.py` |
| `join_film.py` | `film_join/` | `command_line.py` |
| `pack_episode.py` | `episode_pack/` | `command_line.py` |
| `create_project.py` | none, it is one file | |

- `shared/` holds what several tools need: the default configuration (`project_config.py`), calls to FFmpeg (`ffmpeg.py`), decoding video into pictures with exact frame numbers (`video_decoding.py`), reading and labeling colors (`video_colors.py`), the 720×1280 picture that all measurements use (`measuring_canvas.py`), the opening of the mouth (`mouth_opening.py`), the shift between two curves (`curve_matching.py`), sound, fonts and drawing of the contact sheets.
- `vision/` locates hands, faces and bodies with Apple's Vision framework. `apple_vision.swift` is compiled into `tools/.build/` on first use. The clip check sends it decoded frames through a pipe (`vision_pipe.py`) and keeps what it found in `tools/.build/people_cache/` (`people_locator.py`), so a second run on the same clip skips that step. The mouth check of `join_film.py` keeps its results there too. A new FFmpeg (another program or another version), macOS version or Vision program starts a fresh entry. Delete the folder to free the space.
- Each file is named after the one thing it takes care of, such as `film_join/cut_points.py` or `episode_pack/subtitles.py`.

Style of the code: short functions whose names say what they do. A function only has a docstring when it calls something outside Python, such as FFmpeg, the Swift compiler or Apple Vision. If a function seems to need a comment, split it or find a better name.
