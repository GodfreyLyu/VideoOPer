# Workflow

Finish, look at and approve each step before you start the next. Get a separate quote and approval for every step that costs money.

## 1. Watch the source and write a plan

Note the length, the frame rate, when the motion changes, where the hands land and what is hidden. Divide the footage by motion into parts of a few seconds. Let neighboring parts overlap by about 0.5 s of source time, so that there is room to choose a cut point later. Fill in `EP01/Production_Plan.md`.

## 2. Portrait and set

Settle the lead's face and the set before you make any video. Once the portrait is chosen, add it to `face.refs` in `videooper.json` and check every start frame and every clip with a visible face against it. The template `reference/Lead/README.md` shows how to describe the face.

## 3. Try the hardest part first

Pick the part with the most complex motion, the one most likely to give the trick away, or one in which the lead speaks. Make the other parts after it is approved.

## 4. Generate and check part by part

```bash
python3 tools/check_clip.py EP01/Phase4/raw/S01.mp4 EP01/source/original.mov --from 0 --to 9
python3 tools/check_face.py EP01/Phase4/raw/S01.mp4
```

Read the report that is printed, then look at `sheet.jpg` once. Take extra screenshots only for moments that are suspect or unclear. A clip that is 0.1 s late or a few pixels off does not have to be made again, because the join can correct it. Wrong motion, wrong fingers or another face do.

## 5. Match colors and join

```bash
python3 tools/join_film.py --example
python3 tools/match_colors.py EP01/Phase5/edit/film.json
python3 tools/join_film.py EP01/Phase5/edit/film.json --check
python3 tools/join_film.py EP01/Phase5/edit/film.json --seams
python3 tools/join_film.py EP01/Phase5/edit/film.json --draft --from 14 --to 19
python3 tools/join_film.py EP01/Phase5/edit/film.json
```

The first command prints a sample timeline and explains every item. Fill it in and save it as `film.json`. After the color match, put the path of `color.json` into `color` in `film.json`. Use `--draft` to try a seam as often as you like, it takes a few seconds.

At the end, watch `Preview.mp4` once at normal speed.

## 6. Pack after approval

```bash
python3 tools/pack_episode.py EP01/Phase5/film_v01/pack.json --by NAME
```

This gives you the version with sound, the silent version, the opening on its own, the comparison, the dialogue tracks, subtitles, a timeline and a project zip. The tool unpacks the zip into an empty folder, builds everything again and confirms that the result is identical byte for byte. Then it updates `manifest.json` and `Handoff.md`.

## Working with AI agents

These tools were made so that an agent watches less video and does not keep rewriting the same scripts. A few habits that help:

- Keep the rules in `AGENTS.md` and progress only in `Handoff.md`, so that every agent who takes over reads the same two files.
- Update `Handoff.md` before a long task and after each key step. Do not wait until the usage limit is nearly reached.
- Say what has been verified and what has not. A passed automatic check does not mean that someone has watched or listened.
- An approval covers only what was described, and does not carry over to the next phase.
- Let only one person or agent write to the same files at a time.
