from itertools import pairwise

import numpy as np

from film_join.film_size import HEIGHT, WIDTH
from film_join.frame_adjustments import adjust_position, read_gain_steps
from shared.errors import Stop
from shared.ffmpeg import delivered_picture_size, list_frame_times, probe_media
from shared.files import sha256_of
from shared.project_config import PROJECT_FOLDER

REQUIRED_ITEMS = ("name", "file", "to")
OPTIONAL_ITEMS = (
    "source",
    "clip_from_s",
    "lag",
    "move",
    "scale",
    "trim",
    "gain",
    "soft",
    "ease_s",
    "dissolve_s",
    "tone",
    "match_color",
)


def check_part_items(settings):
    for item in REQUIRED_ITEMS:
        if settings.get(item) is None:
            raise Stop(f"one of the parts has no {item}")
    unknown = set(settings) - {*REQUIRED_ITEMS, *OPTIONAL_ITEMS}
    if unknown:
        raise Stop(f"unknown item in {settings['name']}: " + ", ".join(sorted(unknown)))


def probe_clip(path, file):
    media = probe_media(path)
    size = media["video"] and delivered_picture_size(path)
    if not size:
        raise Stop(f"{file} has no picture")
    width, height = size
    if abs(width / height - WIDTH / HEIGHT) > 0.01:
        raise Stop(f"{file} is {width}x{height}, not 9:16")
    return media


def read_lag(settings):
    lag = settings.get("lag") or [[0, 0]]
    if any(later[0] <= earlier[0] for earlier, later in pairwise(lag)):
        raise Stop(f"lag of {settings['name']} is not in time order")
    return lag


class Part:
    def __init__(self, settings):
        check_part_items(settings)
        self.settings = settings
        self.name = settings["name"]
        self.file = settings["file"]
        self.path = PROJECT_FOLDER / self.file
        media = probe_clip(self.path, self.file)
        self.video = media["video"]
        self.frame_rate = self.video["fps"]
        self.frame_times = list_frame_times(self.path)
        self.frame_count = len(self.frame_times)
        self.lag = read_lag(settings)
        self.gain_steps = read_gain_steps(settings.get("gain"))
        self.sha256 = sha256_of(self.path)
        self.source = settings.get("source")
        self.duration = self.source[1] - self.source[0] if self.source else media["duration"]
        self.clip_start = settings.get("clip_from_s") or 0
        self.ease_seconds = settings.get("ease_s") or 0
        self.dissolve_seconds = settings.get("dissolve_s") or 0
        self.takes_part_in_color_match = settings.get("match_color", bool(self.source))
        self.ease_pixels = None
        self.sampled_frames = {}

    def place_in_film(self, first_frame, end_frame):
        self.first_frame = first_frame
        self.end_frame = end_frame

    def set_used_clip_frames(self, first, last):
        self.first_clip_frame = first
        self.last_clip_frame = last

    @property
    def length(self):
        return self.end_frame - self.first_frame

    def correct_timing(self, seconds):
        return seconds + np.interp(seconds, [at for at, _ in self.lag], [shift for _, shift in self.lag])

    def adjust_position(self, picture):
        settings = self.settings
        return adjust_position(picture, settings.get("trim"), settings.get("move"), settings.get("scale"))

    def progress_at(self, clip_frame):
        used = max(1, self.last_clip_frame - self.first_clip_frame)
        return (clip_frame - self.first_clip_frame) / used
