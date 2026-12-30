import cv2
import numpy as np

from color_match.color_space import smooth_step, split_luma_chroma
from film_join.film_size import FILM_PIXELS_PER_REPORT_PIXEL, HEIGHT, WIDTH
from film_join.picture_shift import blur, measure_shift, shift_picture
from shared.errors import Stop

MEASURING_WIDTH, MEASURING_HEIGHT = 360, 640
LARGEST_SHIFT = 14 * FILM_PIXELS_PER_REPORT_PIXEL


def read_brightness(film, part, clip_frames):
    return [
        cv2.resize(
            split_luma_chroma(film.finished_picture(part, number, picture))[0],
            (MEASURING_WIDTH, MEASURING_HEIGHT),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        for number, picture in film.decode(part, max(clip_frames))
        if number in clip_frames
    ]


def read_frames_at_seam(film, previous, part):
    last = film.clip_frame(previous, part.first_frame - 1)
    first = film.clip_frame(part, part.first_frame)
    if last < 1 or first + 1 >= part.frame_count:
        raise Stop(f"too few frames around the seam of {part.name} for ease_s")
    before_last, last = read_brightness(film, previous, (last - 1, last))
    first, after_first = read_brightness(film, part, (first, first + 1))
    return before_last, last, first, after_first


def where_shift_helps(last, first, shift):
    without = blur(np.abs(last - first), 10)
    with_shift = blur(np.abs(last - shift_picture(first, shift)), 10)
    improvement = (without - with_shift) / (without + 2e-3)
    return blur(smooth_step(improvement, 0.08, 0.35).astype(np.float32), 6)


def enlarge_to_film_size(shift):
    smooth = blur(shift.astype(np.float32), 8) * (WIDTH / MEASURING_WIDTH)
    return cv2.resize(smooth, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def limit_shift(shift, distance):
    if distance.max() <= LARGEST_SHIFT:
        return shift
    return shift * np.minimum(1, LARGEST_SHIFT / np.maximum(distance, 1e-3))


def measure_ease_shift(film, part_number):
    previous, part = film.parts[part_number - 1], film.parts[part_number]
    before_last, last, first, after_first = read_frames_at_seam(film, previous, part)
    seam_shift = measure_shift(last, first)
    usual_motion = (measure_shift(before_last, last) + measure_shift(first, after_first)) / 2
    confidence = where_shift_helps(last, first, seam_shift)
    shift = np.stack([enlarge_to_film_size(axis * confidence) for axis in seam_shift - usual_motion])
    distance = np.hypot(*shift)
    part.ease_pixels = [
        round(float(np.percentile(distance, 95)), 1),
        round(float(min(LARGEST_SHIFT, distance.max())), 1),
    ]
    return limit_shift(shift, distance).astype(np.float32)
