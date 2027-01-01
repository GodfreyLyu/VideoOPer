# VideoOPer

Local command-line tools for making vertical short films out of AI-generated clips. They measure, flag suspicious frames, build contact sheets, join, grade and verify, so that a person or an AI agent only has to look at the moments that matter.

They fit this workflow: you have real footage, you use a video-editing model to replace people and places a few seconds at a time while keeping the original motion, and you need to join the returned clips into one 9:16 film. Shots without source footage can use part of the toolset.

Nothing here goes online, uploads anything or calls a paid service. The tools do not generate video.

![Contact sheet from the clip check, drawn by the demo script](docs/images/qc_sheet.jpg)

## The tools

| When | Tool | What it does | Still needs eyes |
| --- | --- | --- | --- |
| A clip comes back | `check_clip.py`, clip check | Compares timing, hand position, body size and the movement of the mouth with the source. Finds flashes, freezes, jumps and black edges | Fingers, real contact |
| A picture or clip with the lead's face comes back | `check_face.py`, face check | Picks frames with speech, turning and a lowered head, puts them beside the reference portrait, scores the similarity and follows the identity over time. With the source it also compares the skin texture | Age, likeness |
| A film or clip comes back in a new version | `compare_versions.py`, version comparison | Compares two versions frame by frame, also when the old picture sits moved or scaled in the new one, lists what changed and where, and checks that protected areas such as hands stayed the same | Whether the changes look good |
| A film gets a new head, clothes or body | `check_body_follow.py`, body follow check | Follows head, shoulders and chest in the film and in the source, and finds frames where a part does not move with the real body or parts come apart. Says clear mismatch, unclear or passes | Whether the motion looks natural |
| All clips are approved | `match_colors.py`, color match | Solves white balance and brightness per clip against one reference frame | A glance at the board |
| After the color match | `join_film.py`, seams and joining | Joins clips from one timeline file, smooths seams, places dialogue and can move a line to the mouth, encodes the picture once | Whether seams feel natural |
| The person has to be cut out | `draft_matte.py`, matte draft | Writes a first mask of the person and what the person holds for every frame. Names frames where nothing was found and where the white area jumps | Every mask you use, above all hair ties, chairs and fingers |
| A person was cut out of a film | `check_outline.py`, outline check | Finds places in the masks that are wrong for only one or two frames: notches, holes, lost fingers, patches of background, empty masks | Fast motion, faults that last longer |
| You work on single pictures | `split_video.py`, `export_silent_film.py`, split and silent export | Writes every frame of a video as a picture. Encodes finished pictures as a silent film with exact frame times and checks every frame of the file | Watching at normal speed |
| The film is approved | `pack_episode.py`, packing | Exports the versions with sound, silent, opening and comparison plus a project zip, verifies and records each one | Listening, playback on a phone |

`create_project.py` creates a new video project with a config file, working rules and prompt templates.

## Requirements

- Python 3.12. Other versions have not been fully tested. FFmpeg comes with `imageio-ffmpeg`, so you do not have to install it.
- The clip check and the face check need macOS and the Xcode command line tools, because they use Apple's Vision framework to locate hands, faces and bodies. The matte draft needs macOS 14 or newer and the same command line tools.
- The other tools use nothing specific to macOS, but have only been run there.

```bash
git clone <repository-url> VideoOPer
cd VideoOPer
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

After that, plain `python3` works. The tools switch to the `.venv` of this repository when a dependency is missing.

## Try the demo

All demo media is drawn by a script in about 10 seconds. There are no real people in it.

```bash
python3 examples/make_demo.py demo
```

It prints five commands to run in order. `S02_bad.mp4` has three faults on purpose: motion that is 0.2 s late, one flash and a freeze of a few frames. The clip check should find all of them.

## Start your own project

```bash
python3 tools/create_project.py ~/Videos/MySeries --name "My Series"
```

The new folder contains:

| File | Use |
| --- | --- |
| `videooper.json` | Size of the film, reference portraits, sample areas for color, thresholds. See [Configuration](docs/config.md) |
| `AGENTS.md`, `CLAUDE.md` | Working rules for AI agents. Change them to suit you |
| `Handoff.md`, `manifest.json` | Progress record and file list, updated by the packing tool |
| `EP01/Production_Plan.md` | Template for a production plan |
| `reference/Lead/README.md`, `prompts/` | Rules for the lead's face and three prompt templates |

Then follow the [workflow](docs/workflow.md). [Tools](docs/tools.md) explains how to use each tool, how to read the numbers and what the limits are. [Lessons](docs/lessons.md) lists what went wrong before.

## Before you use it

- Make sure the people in your source footage agree to this use, and that you have the rights to your reference images and voices.
- Label AI-generated content as your platform requires.
- Contact sheets from the clip check and comparison videos show source footage. Do not publish them. The packing tool refuses to put them in the project zip, but it recognizes them by file and folder name, so a renamed file can slip through.

## Limits

- 9:16 only.
- The thresholds come from about a dozen clips of one film. Expect false alarms or misses on other material, and adjust them in the config.
- Good numbers do not mean a good picture. Always look at fingers, contact and the age of a face.

## Tests

```bash
.venv/bin/python -m unittest discover tests
```

It takes about a minute. Most tests check one function at a time. The rest make the demo project and run the tools on it. To test one tool only, add its file, such as `-p "test_film_join.py"`.

This repository contains no faces, so the face check is tested with made-up face positions. How well it judges a real face still has to be checked with your own clips.

[Ruff](https://docs.astral.sh/ruff/) looks for mistakes in the Python code and keeps its layout the same everywhere. Install it with `pip install ruff` (tested with 0.17.8) and run both commands before you commit a change. The settings are in `ruff.toml`.

```bash
ruff check
ruff format
```

## License

[MIT](LICENSE), copyright GodfreyLyu.
