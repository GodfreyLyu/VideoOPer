import json

import cv2
import numpy as np

from film_join.film_size import HEIGHT, WIDTH
from film_join.frame_plan import part_number_at
from shared.ffmpeg import ffmpeg_program
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from shared.mouth_opening import mouth_opening_per_frame, smooth_mouth_opening
from vision.people_locator import PeopleLocator

PICTURE_SIZE = (CANVAS_WIDTH // 2, CANVAS_HEIGHT // 2)


def clip_positions_on_screen(film, first, end):
    positions = []
    for film_frame in range(first, end):
        number = part_number_at(film, film_frame)
        part = film.parts[number]
        positions.append((number, float(np.clip(film.clip_position(part, film_frame), 0, part.frame_count - 1))))
    return positions


def neighbouring_frames(position):
    return int(np.floor(position)), int(np.ceil(position))


def small_pictures(film, part, clip_frames):
    wanted = set(clip_frames)
    for number, picture in film.decode(part, min(wanted), max(wanted)):
        if number in wanted:
            yield number, cv2.resize(picture, PICTURE_SIZE, interpolation=cv2.INTER_AREA)


def pictures_description(part, clip_frames):
    adjustments = {item: part.settings.get(item) for item in ("trim", "move", "scale")}
    settings = [part.sha256, sorted(set(clip_frames)), adjustments, [WIDTH, HEIGHT], PICTURE_SIZE, ffmpeg_program()]
    return "mouth on screen " + json.dumps(settings)


def mouth_openings_in_part(film, part, clip_frames):
    numbers = []
    with PeopleLocator(PICTURE_SIZE, pictures_description(part, clip_frames)) as locator:
        for number, picture in small_pictures(film, part, clip_frames):
            locator.send(picture)
            numbers.append(number)
        people = locator.people()
    return dict(zip(numbers, mouth_opening_per_frame(people, PICTURE_SIZE[0]), strict=True))


def opening_at(openings, part_number, position):
    before, after = neighbouring_frames(position)
    earlier, later = openings.get((part_number, before), np.nan), openings.get((part_number, after), np.nan)
    return earlier + (position - before) * (later - earlier) if after > before else earlier


def mouth_opening_on_screen(film, first, end):
    positions = clip_positions_on_screen(film, first, end)
    openings = {}
    for part_number in dict.fromkeys(number for number, _ in positions):
        needed = [frame for number, at in positions if number == part_number for frame in neighbouring_frames(at)]
        in_part = mouth_openings_in_part(film, film.parts[part_number], needed)
        openings |= {(part_number, clip_frame): opening for clip_frame, opening in in_part.items()}
    return smooth_mouth_opening(np.array([opening_at(openings, number, at) for number, at in positions]))
