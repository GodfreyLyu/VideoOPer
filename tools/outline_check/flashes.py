from dataclasses import dataclass

import numpy as np

from outline_check.film_scale import FilmScale
from outline_check.odd_places import find_odd_places, is_empty, is_full

SAME_PLACE_ABOVE = 0.5


@dataclass
class Flash:
    places: list
    is_film_still: bool = False

    @property
    def worst(self):
        return max(self.places, key=lambda place: place.visibility)

    @property
    def frames(self):
        return [place.frame for place in self.places]

    @property
    def may_be_motion(self):
        return len(self.places) == 1 and self.worst.may_be_motion and not self.is_film_still


@dataclass(frozen=True)
class OutlineCheck:
    flashes: list
    empty_frames: list
    full_frames: list

    @property
    def faults(self):
        return [flash for flash in self.flashes if not flash.may_be_motion]

    @property
    def possible_motions(self):
        return [flash for flash in self.flashes if flash.may_be_motion]


def paint(place, area):
    left, top, width, height = place.box
    picture = np.zeros((area[3] - area[1], area[2] - area[0]), bool)
    picture[top - area[1] : top - area[1] + height, left - area[0] : left - area[0] + width] = place.shape
    return picture


def share_in_common(first, second):
    edges = [(left, top, left + width, top + height) for left, top, width, height in (first.box, second.box)]
    area = (*np.min(edges, 0)[:2], *np.max(edges, 0)[2:])
    pictures = [paint(place, area) for place in (first, second)]
    return np.logical_and(*pictures).sum() / np.logical_or(*pictures).sum()


def continues(flash, place):
    last = flash.places[-1]
    return place.kind == last.kind and share_in_common(last, place) > SAME_PLACE_ABOVE


def join_frames(places):
    flashes, recent = [], []
    for place in places:
        recent = [flash for flash in recent if flash.frames[-1] >= place.frame - 1]
        flash = next((flash for flash in recent if continues(flash, place)), None)
        if flash:
            flash.places.append(place)
        else:
            recent.append(Flash([place]))
            flashes.append(recent[-1])
    return flashes


def check_outline(masks):
    scale = FilmScale(masks.size[0])
    places, empty_frames, full_frames = [], [], []
    for number, neighbors in masks.with_neighbors():
        now = neighbors[len(neighbors) // 2]
        if is_empty(now):
            empty_frames.append(number)
        if is_full(now):
            full_frames.append(number)
        places += find_odd_places(number, neighbors, scale)
    flashes = sorted(join_frames(places), key=lambda flash: -flash.worst.visibility)
    return OutlineCheck(flashes, empty_frames, full_frames)
