from itertools import pairwise

import cv2
import numpy as np

from film_join.film_size import THUMBNAIL_SIZE

MOST_CUT_POINTS = 3
LEAST_SPACING = 0.12
HEAD_ROWS, HAND_ROWS = slice(0, 140), slice(140, 215)


def finished_thumbnails(film, part):
    pictures = [
        film.finished_picture(part, number, cv2.resize(picture, THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA))
        for number, picture in film.decode(part)
    ]
    return np.stack(pictures) * 255


def picture_difference(picture, other):
    difference = abs(picture - other).mean(2)
    return float(difference[HAND_ROWS].mean() + difference[HEAD_ROWS].mean())


def compare_overlap(film, part, following, part_pictures, following_pictures):
    differences = {}
    for film_frame in range(part.first_frame + 2, following.end_frame - 1):
        part_has_ended = film.clip_position(part, film_frame) >= part.frame_count
        if part_has_ended or film.clip_position(following, film_frame) < 0:
            continue
        last = part_pictures[film.clip_frame(part, film_frame - 1)]
        first = following_pictures[film.clip_frame(following, film_frame)]
        differences[film_frame] = picture_difference(last, first)
    return differences


def closest_cut_points(differences, frame_rate):
    chosen = []
    for film_frame in sorted(differences, key=lambda frame: (differences[frame], frame)):
        if all(abs(film_frame - other) > frame_rate * LEAST_SPACING for other in chosen):
            chosen.append(film_frame)
    return chosen[:MOST_CUT_POINTS]


def describe_cut_points(film, seam, current, differences):
    if not differences:
        return f"- {seam}: no overlap, the only possible cut is at {current / film.fps:.3f} s"
    now = f"{differences[current]:.1f}" if current in differences else "not comparable"
    closest = [
        f"{frame / film.fps:.3f} s ({differences[frame]:.1f})" for frame in closest_cut_points(differences, film.fps)
    ]
    return f"- {seam}: now at {current / film.fps:.3f} s, difference {now}. Closest cut points: {', '.join(closest)}"


def find_cut_points(film):
    lines = []
    thumbnails = {}
    for part, following in pairwise(film.parts):
        seam = f"{part.name} to {following.name}"
        if not (part.source and following.source):
            lines.append(f"- {seam}: change of scene, no overlap to compare")
            continue
        part_pictures = thumbnails.pop(part.name, None)
        if part_pictures is None:
            part_pictures = finished_thumbnails(film, part)
        thumbnails[following.name] = finished_thumbnails(film, following)
        differences = compare_overlap(film, part, following, part_pictures, thumbnails[following.name])
        lines.append(describe_cut_points(film, seam, following.first_frame, differences))
    return lines
