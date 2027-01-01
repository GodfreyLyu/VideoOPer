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

Every frame is fitted into 720×1280, with black bars where the shape differs, and all pixel numbers refer to that size. No frames are written to disk. The positions of hands, faces and bodies are kept in `tools/.build/people_cache/`, so a second run on the same clip is faster. Delete that folder to free the space.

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

- **When it stops.** Wrong picture format (it needs 720×1280 H.264 yuv420p with BT.709 colors in limited range, or no color labels), a rotation flag, dialogue length or subtitles that do not fit, results of the same name, source footage or a comparison in the project zip, or a rebuild that differs. Fix what the message says and do not work around it.
- **Shared records.** If `manifest.json` or `Handoff.md` changed in the last 3 minutes, or someone changes them while the tool is writing, it leaves them alone and only keeps the delivered files. Once you know that no other task is writing, add the records with `--register-only`, or use `--force` from the start. Old versions are kept in `archive/`.
- **Project zip.** List every clip, script and prompt needed to make the picture again in `project_files`. The tool can only prove that the delivered files can be rebuilt from the approved picture, not that the picture itself can be made again. The zip includes `videooper.json` and the tools it needs.
- To try it out, add `--test empty_folder`. Everything goes there and the real records stay untouched.
- The comparison video differs very slightly each time it is encoded. All other videos are identical byte for byte when made again.

## 6. Version comparison: `compare_versions.py`

Run it when a clip or film was changed and some areas had to stay as they were, for example a new head on a body whose hands are approved. 150 frames take about 20 seconds.

```bash
python3 tools/compare_versions.py frames_v1 frames_v2 --protect hands=masks/hands --protect guitar=masks/guitar
python3 tools/compare_versions.py film_v1.mp4 film_v2.mp4 --protect hands=100,600,400,900
python3 tools/compare_versions.py source_frames film_frames --old-at 0,280,720 --protect person=masks/person
```

- A version is a video or a folder of pictures with the frame number in the name, such as `s129.png`. Both versions need the same frames, and the same picture size unless `--old-at` is given.
- `--protect` names an area that must not change. It takes one mask picture for all frames, a folder with a numbered mask for each frame, or a box as `x0,y0,x1,y1` in pixels of the film. White in a mask is protected. Without `--protect` the tool only lists what changed.
- `--old-at left,top,width` says where the old picture sits in the new one, in pixels of the new one, for a source that was moved or scaled inside a film. Write a negative left edge as `--old-at=-40,280,720`. Masks and boxes are in pixels of the new picture.
- `--frames 129-278` compares only these frames. `--first-frame 129` gives the first frame of a video this number, so that it fits numbered masks or pictures.

Results go to `review/VERSIONS_<new name>/`, one level above the new version, or to the folder named with `--out`: `report.md`, `sheet.jpg` and `versions.json`.

**Pictures or videos.** Lossless pictures such as PNG are compared exactly, as 8 bit colors without transparency: one pixel that differs by one level is a change. Encoding changes every pixel a little, so videos and JPEG pictures are compared in blocks of 16 pixels, and small changes can stay hidden. For proof, compare the frames before encoding.

The limit for encoded pictures comes from two versions of one film of 150 frames at 720×1280. Protected areas that were identical before encoding differed by up to 8.0 levels after it. The same areas moved by one pixel differed by 22 or more. Strong compression and fine colorful detail raise the first number. If areas that are surely unchanged are reported, raise `versions.encoded_difference` (see [Configuration](config.md)).

**Moved or scaled pictures.** Only what the old picture covers is compared, and the sheet stripes the rest. If part of a protected area is not covered, the report names the area and the frames and does not call it unchanged. A move without scaling keeps lossless pictures exact. Scaling changes every pixel, so scaled pictures are compared like encoded ones.

On two films made smaller, scaling alone stayed at 11 levels or less. A shift of half a pixel gave 17 or more, one pixel 34 or more, and a quarter of a pixel was not found. Enlarging hides more: at twice the size, half a pixel gave only 10 to 12 and can pass, one pixel 20 or more. In H.264 copies compression added the most: crf 18 reached 11.6 and crf 23 reached 16, above the limit of 12. Left, top and width are whole pixels, so a film that places the source between pixels may be reported. So may a film that rounds the height of the source, such as 404 or 406 instead of 405. A color grade is a change, 25 levels on one film, so compare with a graded copy of the source.

**Not checked:** what a mask leaves out, whether the changes look good, and the sound.

## 7. Split and silent export: `split_video.py`, `export_silent_film.py`

Run it when you need the single pictures of a video, or a silent film from finished pictures. Checking about 800 frames takes about a minute.

```bash
python3 tools/split_video.py source.mov frames --frames 129-278
python3 tools/export_silent_film.py pictures film.mp4 --times source.mov
python3 tools/export_silent_film.py pictures film.mp4 --fps 30 --check
```

- `split_video.py` writes lossless PNG files named by the frame number in the source, counted from 0, into a new or empty folder, and says whether the frames last equally long. It stops if the picture does not decode cleanly.
- `export_silent_film.py` takes a folder of numbered pictures of one size, with even sides and no gaps. Give exactly one of `--times SOURCE_VIDEO` (frame n lasts as long as frame n of the source) or `--fps` (30, 60, 24000/1001). `--frames 0-804` uses a part; the film starts at 0.
- The film is H.264, yuv420p, BT.709, without sound or metadata, preset slow, crf 14. An existing film is never overwritten.
- Every export is decoded and checked: frame count, start and duration of each frame, size, square pixels, codec, color tags, no sound, and each frame against its picture. A film that fails is not kept. `--check` only checks an existing film.

Results go to `review/EXPORT_<film name>/`, one level above the folder of the film, or to `--out`: `report.md` and `export.json`.

**Limits.** Each frame is compared with its picture as yuv420p can show it, in blocks of 16 pixels, against `versions.encoded_difference` (12). Good films of 720×1280 reached 6.3 to 7.9, and a picture moved by one pixel gave 24 or more. Color detail finer than yuv420p holds is lost in every such film and is not reported. Small differences inside a block and a slight overall shift of brightness or color can stay hidden. This includes a film from another program that was converted with BT.601 and labeled BT.709. Times must match exactly, so a film at a constant 30 fps fails against a source whose times differ by even a microsecond.

## 8. Body follow check: `check_body_follow.py`

Run it when a film has a new head, clothes or body on top of real motion. 150 frames take about 10 seconds, 860 frames a little over a minute.

```bash
python3 tools/check_body_follow.py source.mov film.mp4 --part shoulder=125,425,185,465 --part chest=270,490,400,545
python3 tools/check_body_follow.py source.mov film.mp4 --source-at 0,507,720 --frames 129-278 --film-first-frame 129 --part head=340,200,500,390@170,515,520,605 --part chest=170,515,400,600
```

- Source and film are each a video or a folder of numbered pictures. Frame n of the film is frame n of the source. `--source-first-frame` and `--film-first-frame` number the first frame of a video. Use `--frames` when one is longer. At least 5 frames are needed.
- `--part` names a part and its box as `left,top,right,bottom` in pixels of the film. If the source does not show the part, add an area it does show after an `@`. The tool then predicts the part from the shift and turn of that area. Choose a large area with texture.
- Keep the box inside the body, without background, hands or guitar. A box that includes background follows the background and hides a gap. "Source moves up to" then shows an unexpectedly small number.
- `--source-at left,top,width` says where the source sits in the film. By default it fills the film. Write a negative left edge as `--source-at=-200,0,1120`.
- `--reference` is the frame in which the boxes fit, the middle one by default. The tool carries the boxes from there to 5 frames spread over the film and follows the parts from each of them.

Results go to `review/FOLLOW_<film name>/`, one level above the folder of the film, or to `--out`: `report.md`, `sheet.jpg` and `follow.json`. The sheet shows the worst frames and a usual one. Green is the usual place of a part against the source body, red is where the film shows it.

**Reading the result.** The first line is the verdict, also `verdict` in `follow.json`:

- **Clear mismatch:** a part is over the limit by more than the measurement is uncertain, in at least 5 frames. The tool ends with exit code 1. Look at the named frames, then correct the film there or say why it may stay.
- **Unclear:** over the limit, but short or within the uncertainty, or even one frame could not be measured. Look at the named frames and decide by eye.
- **Passes:** nothing over the limit and every frame measured. Watch the film once at normal speed.

Wrong input also ends with exit code 1, but then there is no report.

Then comes one line per finding, worst first: the part, the frames, the largest distance with its frame and direction, the uncertainty and the limit. "35 px right" means the film shows the part 35 px to the right of its usual place against the source body. Two parts are named together when they come apart in frames where neither is over its own limit. `findings` in `follow.json` holds the same.

Distances are counted from the usual place of a part against the source, its median over all frames. Two frames on opposite sides of it can lie up to twice the limit apart without being named, for example in a slow, steady drift. An offset that is the same in the whole film is not seen.

If a part is wrong in most frames, its wrong place becomes the usual one and the tool names the correct frames instead. This happens easily with an excerpt, so check the whole film and compare the usual frame on the sheet with the source.

**How far to trust it.** Tested on five films at 720 wide, each with 13 combinations of reference frame and box position. Two films with faults of 23 to 46 px were a clear mismatch every time. A drift of about 9 px over the first 10 frames was always found, as clear in 10 of 13 runs. Of two corrected films one was never a clear mismatch. The other was in 1 of 13 runs, for a chest that really lies about 8 to 11 px off. A corrected film is often "unclear", because of small boxes or because a single frame could not be measured, so choose large boxes inside the body.

**Not seen:** whether the motion looks natural. Turning and leaning shift parts of a real body differently, so a small distance is normal. Smooth cloth gives few points to follow. Motion toward the camera hardly shows.

## 9. Outline check: `check_outline.py`

Run it when a person was cut out of a film, before the masks are used. 500 masks take about 6 seconds, or up to 25 with the film.

```bash
python3 tools/check_outline.py masks/person
python3 tools/check_outline.py masks/person --film frames --frames 0-495
```

- `masks/person` is a folder of pictures with the frame number in the name, all of one size. White is the person, soft edges are fine. Color pictures and cut-outs with transparency are refused. At least 3 frames in a row are needed.
- `--film` takes the pictures the masks were made from, a video or a folder, in the same position as the masks. Do not give the finished film with a new background. The sheet then shows the film too, and a change of the mask where the picture stands still always counts as a fault. Use it whenever you can.
- `--frames 129-278` checks only these frames, and every one of them needs a mask. `--film-first-frame` numbers the first frame of a film video.

Results go to `review/OUTLINE_<mask folder name>/`, one level above the folder that holds the masks, or to `--out`: `report.md`, `outline.json` and, when something was found, `sheet.jpg`.

**Reading the result.** "Missing" is a notch, a hole or a lost finger. "Extra" is a rag or a patch of background. The table lists the 20 most visible places, by size and strength. The sheet shows the 8 worst before, during and after. Places where the outline moves anyway are counted separately as "fast motion or a fault". Look at them too when the masks are still rough.

**How far to trust it.** In the finished masks of a calm film 34 of 35 places were real faults. In a film of fast guitar playing only 2 of 20 were, the others were fingers. Of faults added on purpose, nearly all holes and patches from 8 px across were found. Notches at a calm edge were found in 83 to 100% from 14 px wide, at a moving edge in 66 to 96% at 20 px. Rags at a moving edge were found in 50 to 83%. Notches under 12 px are mostly missed. Sizes are for a film 720 wide and grow with the width.

**Not seen:** faults that last longer than two frames, an outline that is steadily wrong, places thinner than about 3 pixels, soft edges that flicker only a little, and the first and last frame, also beside a gap in the numbers. Right next to those, only faults of a single frame are found.

## 10. Matte draft: `draft_matte.py`

Run it when a background or clothes will be replaced and you need a mask of the person. It gives a first draft to repair by hand. 500 frames of 720×1280 take about half a minute. It needs macOS 14 or newer and the Xcode command line tools.

```bash
python3 tools/draft_matte.py frames masks/person
python3 tools/draft_matte.py source.mov masks/person --frames 129-278
```

- The source is a video or a folder of numbered pictures of one size. `--frames 129-278` drafts only these frames. `--first-frame 129` gives the first frame of a video this number.
- Each mask is a gray PNG in full picture size, named by frame number. White is the foreground, and soft edges stay gray. The folder fits `--protect` of `compare_versions.py`.
- The masks folder must be new or empty, so masks repaired by hand are never overwritten. If the tool fails half way, no masks folder is left behind.

Results go to `review/MATTE_<masks folder>/`, one level above the folder that holds the masks, or to `--out`: `report.md` and `sheet.jpg`. The sheet shows five evenly spaced frames, with everything that is cut away in pink.

**Reading the result.** Frames where Apple Vision finds nothing get a black mask and are named in the first line. Frames whose white area grows or shrinks by more than 1% of itself from the frame before are listed, because something often appears or disappears there. Fast motion counts as a jump too. If some masks could not be compared, the report says how many pairs were.

**Limits.** Apple Vision looks for the foreground, not for a person, so it can keep a bag or a bottle. In a film of 496 frames the draft matched the outline repaired by hand to 96% on average and 90% at worst, not counting a blanket that only the repaired outline includes. A hair tie was partly missing in half of the frames, most of one side of a chair was missing, and a bag was added in about 56 frames. The jump list found the bag but not the hair tie. In a clip that shows mainly a leg on a bed, nothing was found in 68 of 150 frames.

**Not checked:** whether the foreground is the person, and whether it is complete. Look at every mask you use.
