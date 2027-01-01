import re
from dataclasses import dataclass
from typing import NamedTuple

from shared.errors import Stop

EDGES = r"\d+,\d+,\d+,\d+"
EXAMPLE = "chest=270,490,400,545"
EXAMPLE_WITH_SOURCE_BOX = "head=250,150,470,400@270,490,400,545"


class Box(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float

    @property
    def center(self):
        return (self.left + self.right) / 2, (self.top + self.bottom) / 2

    @property
    def corners(self):
        return [(self.left, self.top), (self.right, self.top), (self.right, self.bottom), (self.left, self.bottom)]

    def moved(self, right, down):
        return Box(self.left + right, self.top + down, self.right + right, self.bottom + down)

    def is_within(self, outer):
        fits_across = outer.left <= self.left < self.right <= outer.right
        return fits_across and outer.top <= self.top < self.bottom <= outer.bottom


@dataclass(frozen=True)
class BodyPart:
    name: str
    film_box: Box
    source_box: Box

    @property
    def is_predicted(self):
        return self.film_box != self.source_box


def parse_box(text):
    return Box(*map(int, text.split(",")))


def parse_body_part(text):
    found = re.fullmatch(rf"([^=|]+)=({EDGES})(?:@({EDGES}))?", text)
    if not found:
        raise Stop(f"a part must look like {EXAMPLE} or {EXAMPLE_WITH_SOURCE_BOX}, not {text}")
    name, film_box, source_box = found.groups()
    return BodyPart(name, parse_box(film_box), parse_box(source_box or film_box))


def parse_body_parts(texts):
    parts = [parse_body_part(text) for text in texts]
    if len({part.name for part in parts}) < len(parts):
        raise Stop("every part needs its own name")
    return parts


def require_boxes_in_pictures(parts, film_area, source_area):
    for part in parts:
        if not part.film_box.is_within(film_area):
            raise Stop(f"the box of {part.name} is not within the film, {film_area.right:g}x{film_area.bottom:g}")
        if not part.source_box.is_within(source_area):
            left, top, right, bottom = map(round, source_area)
            raise Stop(
                f"the source does not show the box of {part.name}. In the film it covers x {left} to {right} and "
                f"y {top} to {bottom}. Add an area that it shows after an @, such as {EXAMPLE_WITH_SOURCE_BOX}"
            )
