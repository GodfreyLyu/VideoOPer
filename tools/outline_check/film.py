from collections import defaultdict, deque

import cv2

from shared.errors import Stop
from shared.frame_numbers import require_numbers
from shared.picture_size import describe_size, picture_size

LARGEST_HEIGHT_MISMATCH = 0.01
STILL_BELOW = 15


class Film:
    def __init__(self, pictures, masks):
        require_numbers(pictures.path, pictures.numbers, masks.numbers)
        self.pictures = pictures
        self.path = pictures.path
        self.mask_size = masks.size
        self.require_same_proportions(picture_size(next(pictures.pictures(masks.numbers[:1]))))

    def require_same_proportions(self, size):
        height = size[1] * self.mask_size[0] / size[0]
        if abs(height - self.mask_size[1]) > LARGEST_HEIGHT_MISMATCH * self.mask_size[1]:
            raise Stop(
                f"the film is {describe_size(size)} and the masks are {describe_size(self.mask_size)}. "
                "Give the pictures that the masks were made from"
            )

    def frames(self, numbers):
        for picture in self.pictures.pictures(numbers):
            yield cv2.resize(picture, self.mask_size)

    def with_neighbors(self, runs):
        for run in runs:
            pictures = deque(maxlen=3)
            for number, picture in zip(run, self.frames(run), strict=True):
                pictures.append(picture)
                if len(pictures) == pictures.maxlen:
                    yield number - 1, pictures


def change_in_place(pictures, place):
    left, top, width, height = place.box
    before, now, after = [picture[top : top + height, left : left + width] for picture in pictures]
    return max(cv2.absdiff(now, neighbor).max(2)[place.shape].mean() for neighbor in (before, after))


def confirm_with_film(check, film, runs):
    unsure = defaultdict(list)
    for flash in check.possible_motions:
        unsure[flash.worst.frame].append(flash)
    if not unsure:
        return
    for number, pictures in film.with_neighbors(runs):
        for flash in unsure[number]:
            flash.is_film_still = change_in_place(pictures, flash.worst) < STILL_BELOW
