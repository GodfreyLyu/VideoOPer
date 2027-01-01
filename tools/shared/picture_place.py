import re
from typing import NamedTuple

from shared.errors import Stop


class PicturePlace(NamedTuple):
    left: int
    top: int
    width: int

    def height_for(self, size):
        return size[1] * self.width / size[0]


def parse_picture_place(text, of):
    found = re.fullmatch(r"(-?\d+),(-?\d+),(\d+)", text)
    if not found or not int(found[3]):
        raise Stop(f"the place of {of} must be left,top,width such as 0,400,720, not {text}")
    return PicturePlace(*map(int, found.groups()))
