import json

import numpy as np

from create_project import create_project
from demo_media import draw_room, frame_times, write_humming, write_video
from shared.project_config import CONFIG_NAME, TOOLS_FOLDER

OPENING_SECONDS, MAIN_SECONDS = 2.0, 8.0
SOURCE_RATE, CLIP_RATE = 30, 24
SOURCE_SKIN, FILM_SKIN = (196, 150, 122), (214, 168, 140)
COLDER_AND_DARKER = np.array([0.93, 0.96, 1.02], np.float32)
DELAY_SECONDS = 0.2
FLASH_FRAME, FROZEN_FRAMES = 40, range(70, 74)
COLOR_MATCH = {
    "patches": {"wall": [480, 60, 700, 300], "desk": [80, 1120, 640, 1260]},
    "accent": {"name": "cloth", "hue": [18, 26, 45, 51], "y": [0.56, 0.6, 0.8, 0.82]},
}
TIMELINE = {
    "episode": "EP01",
    "phase": "Phase5",
    "fps": 30,
    "main_at_s": OPENING_SECONDS,
    "source": "EP01/source/original.mov",
    "source_from_s": 0,
    "parts": [
        {"name": "Opening", "file": "EP01/Phase3/raw/opening.mp4", "to": OPENING_SECONDS},
        {"name": "S01", "file": "EP01/Phase4/raw/S01.mp4", "source": [0, 4.5], "to": OPENING_SECONDS + 4},
        {
            "name": "S02",
            "file": "EP01/Phase4/raw/S02.mp4",
            "source": [3.5, MAIN_SECONDS],
            "to": OPENING_SECONDS + MAIN_SECONDS,
            "ease_s": 0.4,
        },
    ],
    "color_match": {"reference": "EP01/Phase4/raw/S01.mp4@2"},
    "color": "EP01/Phase5/edit/color/color.json",
    "voice": [
        {"name": "Line1_A", "text": "The first line", "file": "EP01/Phase3/audio/line1.wav", "at": 0.3},
        {"name": "Line2_B", "text": "The second line", "file": "EP01/Phase3/audio/line2.wav", "at": 5.0},
    ],
    "loudness": -17.7,
    "project_files": ["EP01/Production_Plan.md"],
}


class FlashAndFreeze:
    def __init__(self):
        self.frozen_picture = None

    def __call__(self, number, picture):
        if number == FROZEN_FRAMES.start:
            self.frozen_picture = picture
        if number in FROZEN_FRAMES:
            return self.frozen_picture
        return picture * 1.12 if number == FLASH_FRAME else picture


def make_colder_and_darker(_, picture):
    return picture * COLDER_AND_DARKER


def write_source_footage(episode):
    room = draw_room(wall=(92, 104, 118), desk=(120, 116, 112), cloth=(120, 150, 90))
    times = frame_times(0, MAIN_SECONDS, SOURCE_RATE)
    write_video(episode / "source/original.mov", times, SOURCE_RATE, room, SOURCE_SKIN)


def write_generated_clips(episode):
    room = draw_room(wall=(206, 198, 184), desk=(222, 218, 210), cloth=(206, 160, 84))
    clips = episode / "Phase4/raw"
    without_hand = [None] * round((OPENING_SECONDS + 0.5) * CLIP_RATE)
    first_part = frame_times(0, 4.5, CLIP_RATE)
    second_part = frame_times(3.5, MAIN_SECONDS, CLIP_RATE)
    late = second_part - DELAY_SECONDS
    write_video(episode / "Phase3/raw/opening.mp4", without_hand, CLIP_RATE, room * 0.96, FILM_SKIN)
    write_video(clips / "S01.mp4", first_part, CLIP_RATE, room, FILM_SKIN)
    write_video(clips / "S02.mp4", second_part, CLIP_RATE, room, FILM_SKIN, make_colder_and_darker)
    write_video(clips / "S02_bad.mp4", late, CLIP_RATE, room, FILM_SKIN, FlashAndFreeze())


def write_dialogue(episode):
    write_humming(episode / "Phase3/audio/line1.wav", seconds=1.4, pitch=210)
    write_humming(episode / "Phase3/audio/line2.wav", seconds=1.6, pitch=130)


def add_color_areas(config_file):
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["color_match"] = COLOR_MATCH
    config_file.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_timeline(file):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(TIMELINE, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def make_demo(folder):
    project = create_project(folder, "Demo")
    episode = project / "EP01"
    write_source_footage(episode)
    write_generated_clips(episode)
    write_dialogue(episode)
    add_color_areas(project / CONFIG_NAME)
    write_timeline(episode / "Phase5/edit/film.json")
    return project


def print_next_commands(project):
    episode, timeline = project / "EP01", project / "EP01/Phase5/edit/film.json"
    clip, source = episode / "Phase4/raw/S02_bad.mp4", episode / "source/original.mov"
    pack_config = episode / "Phase5/film_v01/pack.json"
    print(f"Demo project ready: {project}\n\nNow try these in order:\n")
    for command in (
        f"check_clip.py {clip} {source} --from 3.5 --to 8",
        f"match_colors.py {timeline}",
        f"join_film.py {timeline} --check",
        f"join_film.py {timeline}",
        f"pack_episode.py {pack_config} --by YOUR_NAME --force",
    ):
        print(f"python3 {TOOLS_FOLDER}/{command}")
