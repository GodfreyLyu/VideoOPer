EXAMPLE = """{
 "episode": "EP01",
 "phase": "Phase6",
 "picture": "EP01/Phase5/film_v01/Picture.mp4",
 "opening_s": 7.5,
 "lines": [
  {"name": "Line1_A", "text": "What is said, exactly as in the picture", "file": "EP01/Phase5/film_v01/Line1_A.wav"},
  {"name": "Line2_B", "text": "What is said", "file": "EP01/Phase5/film_v01/Line2_B.wav"}
 ],
 "dialogue": null,
 "subtitles": null,
 "timeline": null,
 "source": "EP01/source/original.mov",
 "source_from_s": 0,
 "project_files": ["EP01/Production_Plan.md", "EP01/Phase4/*.mp4", "EP01/Phase5/edit/*"]
}
Notes (do not put these in the config)
 picture        the approved final picture, H.264, same size as in videooper.json. Copied as it is, never encoded again
 opening_s      length of the opening, 0 without one
 lines          one entry per line of dialogue, 48 kHz stereo 16 bit, as long as the film and aligned from second 0
 dialogue       the finished dialogue mix. Optional with lines. If given, it is checked against their sum
 subtitles      an SRT file. Without it, subtitles are made from where the sound of each line starts and ends
 timeline       a timeline CSV. Without it, a short one is made with only opening, main part and dialogue
 source         the source footage, only for the comparison video. null if there is none
 source_from_s  second of the source at which the main part starts
 project_files  clips, scripts, prompts and plans needed to make the picture again, wildcards allowed. Source footage and comparisons are refused, following private in videooper.json"""
