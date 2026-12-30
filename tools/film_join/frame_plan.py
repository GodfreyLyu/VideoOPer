from itertools import groupby
from typing import NamedTuple

import numpy as np


class FrameRecipe(NamedTuple):
    part_number: int
    clip_frame: int
    ease_share: float = 0
    dissolve_from: int | None = None
    previous_clip_frame: int | None = None
    opacity: float = 1


def ease_share(seconds, ease_seconds):
    if seconds >= ease_seconds:
        return 0
    return round(float(0.5 * (1 + np.cos(np.pi * seconds / ease_seconds))), 4)


def part_number_at(film, film_frame):
    return next(number for number, part in enumerate(film.parts) if film_frame < part.end_frame)


def plan_frame(film, film_frame, first_shown):
    number = part_number_at(film, film_frame)
    part = film.parts[number]
    clip_frame = film.clip_frame(part, film_frame)
    first = first_shown.setdefault((number, clip_frame), film_frame)
    share = ease_share((first - part.first_frame) / film.fps, part.ease_seconds)
    dissolve_frames = round(part.dissolve_seconds * film.fps)
    into_part = film_frame - part.first_frame
    if into_part >= dissolve_frames:
        return FrameRecipe(number, clip_frame, share)
    previous_clip_frame = film.clip_frame(film.parts[number - 1], film_frame)
    opacity = round((into_part + 1) / (dissolve_frames + 1), 4)
    return FrameRecipe(number, clip_frame, share, number - 1, previous_clip_frame, opacity)


def plan_frames(film, first, end):
    first_shown = {}
    recipes = [plan_frame(film, film_frame, first_shown) for film_frame in range(first, end)]
    return [(recipe, len(list(repeats))) for recipe, repeats in groupby(recipes)]
