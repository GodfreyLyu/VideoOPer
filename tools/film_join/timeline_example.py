EXAMPLE = """{
 "episode": "EP01",
 "phase": "Phase5",
 "fps": 60,
 "main_at_s": 7.5,
 "source": "EP01/source/original.mov",
 "source_from_s": 0,
 "parts": [
  {"name": "Opening1", "file": "EP01/Phase3/raw/opening_1.mp4", "to": 4.25},
  {"name": "Opening2", "file": "EP01/Phase3/raw/opening_2.mp4", "clip_from_s": 0.5, "to": 7.5},
  {"name": "S01", "file": "EP01/Phase4/S01.mp4", "source": [0, 9], "to": 16.18},
  {"name": "S02", "file": "EP01/Phase4/S02.mp4", "source": [8.5, 16.5], "to": 23.5, "lag": [[0, 0], [3, -0.1]], "ease_s": 0.4}
 ],
 "color_match": {"reference": "EP01/Phase4/S01.mp4@2"},
 "color": null,
 "voice": [
  {"name": "Line1_A", "text": "What is said", "file": "EP01/Phase3/audio/a_1.wav", "at": 0.2, "follow_mouth": true},
  {"name": "Line2_B", "text": "What is said", "file": "EP01/Phase3/audio/b_1.wav", "pieces": [[0, 0.43, 4.9], [0.45, 1.2, 5.35]], "lips": true}
 ],
 "loudness": null,
 "project_files": ["EP01/Production_Plan.md"]
}
Notes (do not put these in the file)
 main_at_s       second of the film at which the main part starts, 0 without an opening. source_from_s is the matching second of the source
 parts           in order. to is the second of the film at which the part ends and the next one starts
   source        start and end of this part in the source, in seconds. With it the clip is aligned to the source, without it the clip plays at its own speed
   clip_from_s   without source, the second of the clip to start from
   lag           pairs of [clip second, seconds to pull forward] that correct the timing. If the clip check says 0.1 s late write 0.1, if early write a negative number
   move          [right, down] in pixels of the finished film. scale enlarges, for example 1.03. trim removes black edges, for example {"bottom": 4}
   gain          brightness factors [R, G, B], or [[frame, [R, G, B]], ...]. soft set to true protects highlights
   ease_s        lets the position gap to the previous part fade out over this many seconds, usually 0.4
   dissolve_s    dissolve from the previous part. Only for a change of scene. Not allowed when both parts have source, because the motion would ghost
   tone          grades a shot from another place on its own, for example {"gamma": 0.95, "skin_hue": 3}
   match_color   whether the part takes part in the color match, by default every part with source does
 color_match     reference for the color match. The sample areas can be changed here too, see docs/config.md. Put the color.json that match_colors.py writes into color
 voice           one entry per line. at is the moment it starts, pieces is a list of [from, to, film second] cut from the recording. lips set to true compares the line with the sound that came with the clip; if the clip was changed later and has no sound, give the path of the original clip
   follow_mouth  set to true looks at the mouth in the picture under the line (Apple Vision, so macOS only) and moves the line when mouth and voice clearly agree, by at most 0.25 s (see lips in docs/config.md). Otherwise the line stays where it is, is compared with the sound of the clip as with lips, and the report asks you to watch it. Lines with less than about 5 s of speech are never moved
 loudness        overall loudness, for example -17.7. null leaves it alone"""
