from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np

from body_follow.body_parts import BodyPart
from body_follow.gap import Gap
from body_follow.part_tracking import track_boxes
from body_follow.placed_pictures import MEASURING_WIDTH
from shared.missing_values import missing_values_allowed
from shared.project_config import CONFIG


@dataclass(frozen=True)
class PartMotion:
    part: BodyPart
    source: np.ndarray
    film: np.ndarray

    def shifts(self, motions):
        center = np.array(self.part.film_box.center)
        return motions[:, :, :2] @ center + motions[:, :, 2] - center

    @cached_property
    def source_shifts(self):
        return self.shifts(self.source)

    @cached_property
    def film_shifts(self):
        return self.shifts(self.film)

    @cached_property
    def usual_offset(self):
        with missing_values_allowed():
            return np.nanmedian(self.film_shifts - self.source_shifts, axis=0)

    @property
    def deviations(self):
        return self.film_shifts - self.source_shifts - self.usual_offset

    @property
    def expected(self):
        return self.source + np.column_stack([np.zeros((2, 2)), self.usual_offset])


@dataclass(frozen=True)
class BodyFollow:
    numbers: list
    motions: list
    parts: list
    pairs: list

    @property
    def gaps(self):
        return [*self.parts, *self.pairs]


def largest_allowed(parts, film_width):
    limit = "predicted_px" if any(part.is_predicted for part in parts) else "distance_px"
    return CONFIG["follow"][limit] * film_width / MEASURING_WIDTH


def measure_part(motion, numbers, film_width):
    distances = np.linalg.norm(motion.deviations, axis=1)
    return Gap(motion.part.name, numbers, distances, largest_allowed([motion.part], film_width))


def measure_pair(first, second, numbers, film_width):
    distances = np.linalg.norm(first.deviations - second.deviations, axis=1)
    name = f"{first.part.name} and {second.part.name}"
    return Gap(name, numbers, distances, largest_allowed([first.part, second.part], film_width))


def measure_body_follow(source, film, parts, numbers, reference):
    source_boxes, film_boxes = [part.source_box for part in parts], [part.film_box for part in parts]
    with ThreadPoolExecutor() as pool:
        in_source = pool.submit(track_boxes, source, source_boxes, numbers, reference)
        in_film = pool.submit(track_boxes, film, film_boxes, numbers, reference)
    motions = [PartMotion(*motion) for motion in zip(parts, in_source.result(), in_film.result(), strict=True)]
    width = film.area.right
    return BodyFollow(
        numbers,
        motions,
        [measure_part(motion, numbers, width) for motion in motions],
        [measure_pair(*pair, numbers, width) for pair in combinations(motions, 2)],
    )
