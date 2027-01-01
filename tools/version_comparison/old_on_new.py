from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image

from shared.errors import Stop
from shared.picture_place import PicturePlace
from shared.picture_size import describe_size, picture_size


def require_unchanged_size(number, picture, size, version):
    if picture_size(picture) != size:
        raise Stop(
            f"frame {number} of the {version} version is {describe_size(picture_size(picture))}, not {describe_size(size)} "
            "like its first frame. With --old-at all frames of a version need the same size"
        )


@dataclass(frozen=True)
class OldOnNew:
    place: PicturePlace
    old_size: tuple
    new_size: tuple

    @property
    def is_scaled(self):
        return self.place.width != self.old_size[0]

    @property
    def placed_size(self):
        return self.place.width, max(1, round(self.place.height_for(self.old_size)))

    @property
    def covered_box(self):
        (width, height), (new_width, new_height) = self.placed_size, self.new_size
        left, top = max(0, self.place.left), max(0, self.place.top)
        return left, top, min(new_width, self.place.left + width), min(new_height, self.place.top + height)

    @cached_property
    def covered(self):
        left, top, right, bottom = self.covered_box
        covered = np.zeros((self.new_size[1], self.new_size[0]), bool)
        covered[top:bottom, left:right] = True
        return covered

    def scaled(self, old_picture):
        if not self.is_scaled:
            return old_picture
        return np.asarray(Image.fromarray(old_picture).resize(self.placed_size, Image.BICUBIC))

    def lay(self, number, old_picture, new_picture):
        require_unchanged_size(number, old_picture, self.old_size, "old")
        require_unchanged_size(number, new_picture, self.new_size, "new")
        left, top, right, bottom = self.covered_box
        rows = slice(top - self.place.top, bottom - self.place.top)
        columns = slice(left - self.place.left, right - self.place.left)
        laid = np.zeros_like(new_picture)
        laid[top:bottom, left:right] = self.scaled(old_picture)[rows, columns]
        return laid


def place_old_on_new(place, old_size, new_size):
    old_on_new = OldOnNew(place, old_size, new_size)
    left, top, right, bottom = old_on_new.covered_box
    if left >= right or top >= bottom:
        raise Stop(f"--old-at puts the old picture outside the new picture of {describe_size(new_size)}")
    return old_on_new


def require_same_size(number, old_picture, new_picture):
    if old_picture.shape != new_picture.shape:
        sizes = [describe_size(picture_size(picture)) for picture in (old_picture, new_picture)]
        raise Stop(
            f"frame {number} is {sizes[0]} in the old version and {sizes[1]} in the new one. If the new version shows "
            "the old picture moved or scaled, say where it sits with --old-at left,top,width"
        )


def lay_old_on_new(old_on_new, number, old_picture, new_picture):
    if old_on_new:
        return old_on_new.lay(number, old_picture, new_picture)
    require_same_size(number, old_picture, new_picture)
    return old_picture


def covered_by_old(old_on_new, shape):
    return old_on_new.covered if old_on_new else np.ones(shape, bool)
