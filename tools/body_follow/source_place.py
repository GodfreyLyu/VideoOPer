import re
from typing import NamedTuple

from shared.errors import Stop

LARGEST_HEIGHT_MISMATCH = 0.01


class SourcePlace(NamedTuple):
    left: int
    top: int
    width: int


def parse_source_place(text):
    found = re.fullmatch(r"(-?\d+),(-?\d+),(\d+)", text)
    if not found or not int(found[3]):
        raise Stop(f"the place of the source must be left,top,width such as 0,400,720, not {text}")
    return SourcePlace(*map(int, found.groups()))


def fill_film(source_size, film_size):
    (source_width, source_height), (film_width, film_height) = source_size, film_size
    height = source_height * film_width / source_width
    if abs(height - film_height) > LARGEST_HEIGHT_MISMATCH * film_height:
        raise Stop(
            f"the source is {source_width}x{source_height} and the film {film_width}x{film_height}. "
            "Say where the source sits in the film with --source-at left,top,width"
        )
    return SourcePlace(0, 0, film_width)
