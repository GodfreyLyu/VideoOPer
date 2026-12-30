import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from film_join.film_size import THUMBNAIL_SIZE
from film_join.frame_plan import plan_frames
from film_join.picture_shift import shift_picture
from film_join.seam_easing import measure_ease_shift
from film_join.video_writer import VideoWriter
from shared.errors import Stop
from shared.wording import counted

WORKERS = min(8, os.cpu_count() or 4)
MOST_PENDING = 24
VISIBLE_SHIFT = 0.02


@dataclass
class RenderedFrames:
    thumbnails: list = field(default_factory=list)
    kept: dict = field(default_factory=dict)


class ClipReader:
    def __init__(self, film, part, first_frame):
        self.part = part
        self.frames = film.decode(part, first_frame)
        self.number = first_frame - 1
        self.picture = None

    def read(self, clip_frame):
        while self.number < clip_frame:
            following = next(self.frames, None)
            if following is None:
                raise Stop(
                    f"{self.part.name} ended after {counted(self.number + 1, 'frame')} while decoding, "
                    f"{self.part.frame_count} expected"
                )
            self.number, self.picture = following
        return self.picture

    def close(self):
        self.frames.close()


class FrameComposer:
    def __init__(self, film, ease_shifts):
        self.film = film
        self.ease_shifts = ease_shifts
        self.readers = {}

    def read(self, part_number, clip_frame):
        if part_number not in self.readers:
            self.readers[part_number] = ClipReader(self.film, self.film.parts[part_number], clip_frame)
        return self.readers[part_number].read(clip_frame)

    def close_readers(self, before=None):
        for number in list(self.readers):
            if before is None or number < before:
                self.readers.pop(number).close()

    def compose(self, recipe, picture, previous_picture):
        parts = self.film.parts
        result = self.film.finished_picture(parts[recipe.part_number], recipe.clip_frame, picture)
        if recipe.ease_share:
            result = self.ease_from_previous(result, recipe)
        if recipe.dissolve_from is not None:
            previous_part = parts[recipe.dissolve_from]
            previous = self.film.finished_picture(previous_part, recipe.previous_clip_frame, previous_picture)
            result = result * recipe.opacity + previous * (1 - recipe.opacity)
        finished = np.ascontiguousarray(np.round(result * 255).astype(np.uint8))
        return finished, cv2.resize(finished, THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA)

    def ease_from_previous(self, picture, recipe):
        shift = recipe.ease_share * self.ease_shifts[recipe.part_number]
        interpolation = cv2.INTER_CUBIC if recipe.ease_share >= VISIBLE_SHIFT else cv2.INTER_LINEAR
        return shift_picture(picture, shift, interpolation).clip(0, 1)

    def compose_in_order(self, plan):
        pending = deque()
        with ThreadPoolExecutor(WORKERS) as pool:
            for recipe, repeats in plan:
                picture = self.read(recipe.part_number, recipe.clip_frame)
                previous = None
                if recipe.dissolve_from is not None:
                    previous = self.read(recipe.dissolve_from, recipe.previous_clip_frame)
                pending.append((pool.submit(self.compose, recipe, picture, previous), repeats))
                self.close_readers(before=recipe.part_number - 1)
                if len(pending) > MOST_PENDING:
                    composed, times = pending.popleft()
                    yield *composed.result(), times
            for composed, times in pending:
                yield *composed.result(), times


def measure_ease_shifts(film, plan):
    eased = {recipe.part_number for recipe, _ in plan if recipe.ease_share}
    return {number: measure_ease_shift(film, number) for number in eased}


def write_frames(composer, plan, writer, first, keep):
    rendered = RenderedFrames()
    film_frame = first
    for picture, thumbnail, repeats in composer.compose_in_order(plan):
        for _ in range(repeats):
            if film_frame in keep:
                rendered.kept[film_frame] = picture
            writer.write(picture)
            rendered.thumbnails.append(thumbnail)
            film_frame += 1
    return rendered


def render_film(film, file, first=0, end=None, is_draft=False, keep=()):
    file, end = Path(file), film.frame_count if end is None else end
    if file.exists():
        raise Stop(f"{file} already exists and will not be overwritten")
    plan = plan_frames(film, first, end)
    composer = FrameComposer(film, measure_ease_shifts(film, plan))
    writer = VideoWriter(file, film.fps, is_draft)
    rendered = None
    try:
        rendered = write_frames(composer, plan, writer, first, set(keep))
    except BrokenPipeError:
        pass
    except BaseException:
        writer.abandon()
        raise
    finally:
        composer.close_readers()
    succeeded, messages = writer.finish()
    if not succeeded or rendered is None:
        raise Stop("encoding failed: " + messages[-400:])
    return rendered
