import cv2
import numpy as np

from film_join.frame_plan import part_number_at
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from shared.mouth_opening import mouth_opening_per_frame, smooth_mouth_opening
from vision.apple_vision import locate_people_in_frames

PICTURE_SIZE = (CANVAS_WIDTH // 2, CANVAS_HEIGHT // 2)


def clip_frames_on_screen(film, first, end):
    shown = []
    for film_frame in range(first, end):
        number = part_number_at(film, film_frame)
        shown.append((number, film.clip_frame(film.parts[number], film_frame)))
    return shown


def decode_small_pictures(film, part, clip_frames):
    wanted = set(clip_frames)
    return {
        number: cv2.resize(picture, PICTURE_SIZE, interpolation=cv2.INTER_AREA)
        for number, picture in film.decode(part, min(wanted), max(wanted))
        if number in wanted
    }


def pictures_on_screen(film, shown):
    pictures = {}
    for part_number in dict.fromkeys(number for number, _ in shown):
        clip_frames = [clip_frame for number, clip_frame in shown if number == part_number]
        decoded = decode_small_pictures(film, film.parts[part_number], clip_frames)
        pictures |= {(part_number, clip_frame): picture for clip_frame, picture in decoded.items()}
    return pictures


def mouth_opening_on_screen(film, first, end):
    shown = clip_frames_on_screen(film, first, end)
    pictures = pictures_on_screen(film, shown)
    people = locate_people_in_frames(np.stack(list(pictures.values())))
    openings = dict(zip(pictures, mouth_opening_per_frame(people), strict=True))
    return smooth_mouth_opening(np.array([openings.get(frame, np.nan) for frame in shown]))
