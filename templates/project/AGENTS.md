# {{PROJECT}} working rules

For the people and AI agents who work in this folder. Replace the text in square brackets with your own and delete what does not apply.

Agents: write to the user in the language the user writes in.

## At the start of every session

1. Read this file and [Handoff.md](Handoff.md) first. Then look up `key_files` and `episode_status` in [manifest.json](manifest.json) as needed. There is no need to read every old file.
2. If another task is writing to the same place, stop and report it. Do not write at the same time.
3. A new episode gets its own `EPxx/` folder. Add `source/` (source footage), `PhaseN/raw/` (clips as they came back from the model), `PhaseN/edit/` and `PhaseN/outputs/` as needed. Portraits and sets shared between episodes go in `reference/`.

## What not to do

- Do not spend money, retry, upload or publish without explicit approval. An approval covers only what was described, and does not carry over to the next phase or episode.
- Before spending money, state the model, inputs, length, resolution, unit price, number of runs, total, cost of a retry and upper limit.
- Source footage, and any sheet or comparison that shows it, stays on this computer and out of the project zip.
- Do not overwrite or delete old versions.
- Do not change the real motion, contact or rhythm of the source, and do not invent fingers that are hidden.

## Tools

The tools are in `{{TOOLS}}`. They all run on this computer, cost nothing and upload nothing.

| When | Run |
| --- | --- |
| A clip comes back | `python3 {{TOOLS}}/check_clip.py new.mp4 original.mov --from START --to END` |
| A portrait, start frame or clip with the lead's face comes back | `python3 {{TOOLS}}/check_face.py new.mp4`, or an image |
| A clip or film comes back in a new version | `python3 {{TOOLS}}/compare_versions.py old.mp4 new.mp4 --protect hands=masks/hands` |
| A film gets a new head, clothes or body | `python3 {{TOOLS}}/check_body_follow.py original.mov new.mp4 --part chest=LEFT,TOP,RIGHT,BOTTOM`. Clear mismatch: tell the user the part, the frames and the distance, and do not deliver the film without their decision. Unclear: look at the named frames on `sheet.jpg` and say what you see |
| A person has to be cut out | `python3 {{TOOLS}}/draft_matte.py original.mov masks/person`, a first draft to repair by hand |
| The masks of a person are repaired | `python3 {{TOOLS}}/check_outline.py masks/person --film frames` |
| Single frames have to be edited | `python3 {{TOOLS}}/split_video.py original.mov frames` |
| Finished pictures become a silent film | `python3 {{TOOLS}}/export_silent_film.py pictures film.mp4 --times original.mov` |
| All clips are approved | `python3 {{TOOLS}}/match_colors.py film.json` |
| After the color match | `python3 {{TOOLS}}/join_film.py film.json` |
| The whole film is approved | `python3 {{TOOLS}}/pack_episode.py pack.json --by NAME` |

1. Read the report that the tool prints, then look at its contact sheet once. Take extra screenshots only for moments that are suspect or unclear. Do not extract every frame.
2. Look at the picture even when the report finds nothing. Number of fingers, fused fingers, real contact, natural seams and the age of a face can only be judged by eye.
3. When a tool stops, fix what the message says. Do not work around the check.

## The lead's face

Read [reference/Lead/README.md](reference/Lead/README.md) before you generate a portrait, start frame or video of the lead.

## Delivery

[720×1280, H.264, a version with dialogue and no music, a silent version, separate dialogue tracks, a subtitle file.] Write "not verified" until someone has listened to it and watched it at normal speed.
