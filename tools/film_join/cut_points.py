from itertools import pairwise

import cv2

from film_join.film_size import THUMBNAIL_SIZE

MOST_CUT_POINTS = 3
LEAST_SPACING = 0.12
HEAD_ROWS, HAND_ROWS = slice(0, 140), slice(140, 215)


def thumbnail(picture):
    return cv2.resize(picture, THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA)


def finished_thumbnails(film, part, clip_frames):
    decoded = film.decode(part, min(clip_frames), max(clip_frames))
    return {number: film.finished_picture(part, number, thumbnail(picture)) * 255 for number, picture in decoded}


def picture_difference(picture, other):
    difference = abs(picture - other).mean(2)
    return float(difference[HAND_ROWS].mean() + difference[HEAD_ROWS].mean())


def frames_in_overlap(film, part, following):
    pairs = {}
    for film_frame in range(part.first_frame + 2, following.end_frame - 1):
        part_has_ended = film.clip_position(part, film_frame) >= part.frame_count
        if not part_has_ended and film.clip_position(following, film_frame) >= 0:
            pairs[film_frame] = film.clip_frame(part, film_frame - 1), film.clip_frame(following, film_frame)
    return pairs


def compare_overlap(film, part, following):
    pairs = frames_in_overlap(film, part, following)
    if not pairs:
        return {}
    last_pictures = finished_thumbnails(film, part, [last for last, _ in pairs.values()])
    first_pictures = finished_thumbnails(film, following, [first for _, first in pairs.values()])
    return {
        film_frame: picture_difference(last_pictures[last], first_pictures[first])
        for film_frame, (last, first) in pairs.items()
    }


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
    for part, following in pairwise(film.parts):
        seam = f"{part.name} to {following.name}"
        if not (part.source and following.source):
            lines.append(f"- {seam}: change of scene, no overlap to compare")
            continue
        differences = compare_overlap(film, part, following)
        lines.append(describe_cut_points(film, seam, following.first_frame, differences))
    return lines
