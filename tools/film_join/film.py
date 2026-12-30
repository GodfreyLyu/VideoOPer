import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from color_match.color_settings import read_color_settings
from color_match.grading import grade_other_scene, match_clip_colors
from film_join.film_size import HEIGHT, THUMBNAIL_SIZE, WIDTH
from film_join.frame_adjustments import apply_gain
from film_join.part import Part
from film_join.timeline_checks import check_part_in_film, check_unique_names
from shared.errors import Stop
from shared.ffmpeg import list_frame_times, probe_media
from shared.project_config import CONFIG
from shared.video_colors import to_rgb
from shared.video_decoding import SEEK_MARGIN, decode_frames

FILM_ITEMS = {
    "episode",
    "phase",
    "fps",
    "main_at_s",
    "source",
    "source_from_s",
    "parts",
    "color_match",
    "color",
    "voice",
    "loudness",
    "project_files",
}


def read_timeline(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Stop(f"cannot read {path}: {error}") from error


def group_nearby_frames(frames, largest_gap):
    groups = []
    for frame in sorted(frames):
        if groups and frame - groups[-1][-1] <= largest_gap:
            groups[-1].append(frame)
        else:
            groups.append([frame])
    return groups


def check_film_items(config):
    unknown = set(config) - FILM_ITEMS
    if unknown:
        raise Stop("unknown item in film.json: " + ", ".join(sorted(unknown)))
    if not config.get("parts"):
        raise Stop("parts is empty")


class Film:
    def __init__(self, config):
        self.config = config
        self.color_settings = read_color_settings(config.get("color_match"))
        self.grades = {}
        check_film_items(config)
        self.fps = config.get("fps") or CONFIG["fps"]
        self.main_start = round((config.get("main_at_s") or 0) * self.fps)
        self.source_start = float(config.get("source_from_s") or 0)
        with ThreadPoolExecutor(8) as pool:
            self.parts = list(pool.map(Part, config["parts"]))
        check_unique_names(self.parts)
        self.place_parts()
        self.frame_count = self.parts[-1].end_frame

    @classmethod
    def from_file(cls, path):
        return cls(read_timeline(path))

    @classmethod
    def from_clip(cls, path):
        video = probe_media(path)["video"]
        if not video:
            raise Stop(f"{path} has no picture")
        end = len(list_frame_times(path)) / video["fps"]
        part = {"name": Path(path).stem, "file": str(path), "to": end, "match_color": True}
        return cls({"fps": video["fps"], "parts": [part]})

    def place_parts(self):
        start, previous = 0, None
        for part in self.parts:
            end = round(part.settings["to"] * self.fps)
            part.place_in_film(start, end)
            check_part_in_film(self, part, previous)
            part.set_used_clip_frames(self.clip_frame(part, start), self.clip_frame(part, end - 1))
            start, previous = end, part

    @property
    def seconds(self):
        return self.frame_count / self.fps

    @property
    def main_start_seconds(self):
        return self.main_start / self.fps

    def source_seconds(self, film_seconds):
        return film_seconds - self.main_start_seconds + self.source_start

    def matched_parts(self):
        return [part for part in self.parts if part.takes_part_in_color_match]

    def clip_position(self, part, film_frame):
        if part.source:
            seconds = (film_frame - self.main_start) / self.fps + self.source_start - part.source[0]
            return part.correct_timing(seconds) * part.frame_count / part.duration + 1e-4
        seconds = part.correct_timing((film_frame - part.first_frame) / self.fps)
        return round(part.clip_start * part.frame_rate) + seconds * part.frame_rate + 1e-6

    def clip_frame(self, part, film_frame):
        return int(np.clip(np.floor(self.clip_position(part, film_frame)), 0, part.frame_count - 1))

    def apply_color_match(self, result):
        for part in self.matched_parts():
            if part.name not in result["grade"]:
                raise Stop(f"{part.name} is not in color.json, run match_colors.py again")
            if result["files"].get(part.name) != part.sha256:
                raise Stop(f"the clip of {part.name} changed after the color match, run match_colors.py again")
        self.grades = {part.name: result["grade"][part.name] for part in self.matched_parts()}
        self.color_settings = result["settings"]

    def decode(self, part, first_frame=0, last_frame=None):
        filters = [to_rgb(part.video, f"w={WIDTH}", f"h={HEIGHT}")]
        frames = decode_frames(part.path, (WIDTH, HEIGHT), filters, part.frame_times, first_frame, last_frame)
        for number, picture in frames:
            yield number, part.adjust_position(picture)

    def grade_picture(self, part, clip_frame, picture, grades, color_settings):
        picture = picture.astype(np.float32) / 255
        if part.gain_steps:
            picture = apply_gain(picture, part.gain_steps, clip_frame, part.settings.get("soft"))
        if grades and part.name in grades:
            progress = part.progress_at(clip_frame)
            picture = match_clip_colors(picture, progress, grades[part.name], color_settings)
        tone = part.settings.get("tone")
        return grade_other_scene(picture, tone) if tone else picture

    def finished_picture(self, part, clip_frame, picture):
        return self.grade_picture(part, clip_frame, picture, self.grades, self.color_settings)

    def read_frames(self, part, clip_frames):
        missing = set(clip_frames) - set(part.sampled_frames)
        for group in group_nearby_frames(missing, 2 * SEEK_MARGIN * part.frame_rate):
            decoded = self.decode(part, group[0], group[-1])
            part.sampled_frames |= {number: picture for number, picture in decoded if number in missing}
        return [part.sampled_frames[number] for number in clip_frames]

    def sample(self, part, progress, grades, color_settings, full_size=False):
        used = part.last_clip_frame - part.first_clip_frame
        clip_frames = [int(part.first_clip_frame + share * used) for share in progress]
        pictures = self.read_frames(part, clip_frames)
        if not full_size:
            pictures = [cv2.resize(picture, THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA) for picture in pictures]
        return [
            self.grade_picture(part, number, picture, grades, color_settings)
            for number, picture in zip(clip_frames, pictures, strict=True)
        ]
