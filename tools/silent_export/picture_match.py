import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shared.ffmpeg import probe_media
from shared.picture_difference import pixel_difference
from shared.picture_size import pictures_of_one_size
from shared.video_colors import to_rgb
from shared.video_decoding import decode_pictures
from silent_export.lossless_reference import write_reference

LEAST_MOVED_PIXELS = 64


@dataclass(frozen=True)
class PictureMatch:
    largest_difference: float | None
    worst_frame: int | None
    different_frames: list
    misplaced_frames: list


def with_neighbours(pictures):
    previous, current = None, next(pictures, None)
    while current is not None:
        following = next(pictures, None)
        yield current, [picture for picture in (previous, following) if picture is not None]
        previous, current = current, following


def looks_more_like(frame, other, own, limit):
    moved = pixel_difference(own, other) > limit
    if moved.sum() < LEAST_MOVED_PIXELS:
        return False
    return pixel_difference(frame, other)[moved].mean() < pixel_difference(frame, own)[moved].mean()


def match_frame(frame, picture, neighbours, rule):
    everywhere = np.ones(picture.shape[:2], bool)
    difference = float(rule.measure(picture, frame, everywhere).max())
    is_misplaced = any(looks_more_like(frame, other, picture, rule.largest_allowed) for other in neighbours)
    return difference, is_misplaced


def decode_film(film, video):
    return closing(decode_pictures(film, video["size"], [to_rgb(video)]))


def compare_frames(numbers, frames, references, rule):
    differences, misplaced = {}, []
    for number, frame, (picture, neighbours) in zip(numbers, frames, with_neighbours(references), strict=False):
        if frame.shape != picture.shape:
            break
        differences[number], is_misplaced = match_frame(frame, picture, neighbours, rule)
        if is_misplaced:
            misplaced.append(number)
    return differences, misplaced


def summarize(differences, misplaced, limit):
    if not differences:
        return PictureMatch(None, None, [], [])
    worst = max(differences, key=differences.get)
    different = [number for number, difference in differences.items() if difference > limit]
    return PictureMatch(round(differences[worst], 2), worst, different, misplaced)


def match_pictures(film, video, pictures, numbers, size, rule):
    with tempfile.TemporaryDirectory(prefix="videooper_reference_") as temporary:
        reference = Path(temporary) / "reference.mp4"
        write_reference(reference, size, pictures_of_one_size(pictures, numbers, size))
        with decode_film(film, video) as frames, decode_film(reference, probe_media(reference)["video"]) as references:
            differences, misplaced = compare_frames(numbers, frames, references, rule)
    return summarize(differences, misplaced, rule.largest_allowed)
