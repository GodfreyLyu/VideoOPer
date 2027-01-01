from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from body_follow.body_parts import BodyPart
from body_follow.gap import SOURCE_BODY, Gap
from body_follow.part_tracking import track_boxes
from body_follow.placed_pictures import MEASURING_WIDTH
from body_follow.reference_tracking import carried_box, choose_references, shift_of, track_from_references
from shared.missing_values import missing_values_allowed
from shared.project_config import CONFIG


@dataclass(frozen=True)
class PartMotion:
    part: BodyPart
    source: np.ndarray
    film: np.ndarray
    gap: Gap

    @property
    def source_shifts(self):
        return shift_of(self.source, self.part.film_box.center)

    @property
    def film_shifts(self):
        return shift_of(self.film, self.part.film_box.center)

    @property
    def expected(self):
        return self.film - np.concatenate([np.zeros((len(self.film), 2, 2)), self.gap.deviations[:, :, None]], axis=2)


@dataclass(frozen=True)
class BodyFollow:
    numbers: list
    motions: list
    pairs: list

    @property
    def parts(self):
        return [motion.gap for motion in self.motions]

    @property
    def gaps(self):
        return [*self.parts, *self.pairs]


def largest_allowed(part, film_width):
    limit = "predicted_px" if part.is_predicted else "distance_px"
    return CONFIG["follow"][limit] * film_width / MEASURING_WIDTH


def deviations_from_usual(source_shifts, film_shifts):
    offsets = film_shifts - source_shifts
    return offsets - np.nanmedian(offsets, axis=0)


def combine_references(deviations, limit):
    middle = np.nanmedian(deviations, axis=0)
    uncertainty = np.nanmax(np.linalg.norm(deviations - middle, axis=2), axis=0)
    is_found = 2 * np.isfinite(deviations[..., 0]).sum(axis=0) > len(deviations)
    is_clearly_over_limit = np.linalg.norm(middle, axis=1) - uncertainty > limit
    is_measured = is_found & ((uncertainty <= limit) | is_clearly_over_limit)
    return np.where(is_measured[:, None], middle, np.nan), np.where(is_measured, uncertainty, np.nan)


def measure_deviations(part, limit, film_motions, references, from_source, from_film):
    if not len(references):
        return np.full((len(film_motions), 2), np.nan), np.full(len(film_motions), np.nan)
    centers = [carried_box(part.film_box, film_motions[position]).center for position in references]
    with missing_values_allowed():
        deviations = [
            deviations_from_usual(shift_of(in_source, center), shift_of(in_film, center))
            for in_source, in_film, center in zip(from_source, from_film, centers, strict=True)
        ]
        return combine_references(np.array(deviations), limit)


def measure_pair(first, second):
    return Gap(
        first.part,
        second.part,
        first.numbers,
        first.deviations - second.deviations,
        first.uncertainty + second.uncertainty,
        max(first.limit, second.limit),
    )


def measure_part(part, numbers, film_width, references, in_source, in_film, from_source, from_film):
    limit = largest_allowed(part, film_width)
    deviations, uncertainty = measure_deviations(part, limit, in_film, references, from_source, from_film)
    gap = Gap(part.name, SOURCE_BODY, numbers, deviations, uncertainty, limit)
    return PartMotion(part, in_source, in_film, gap)


def measure_body_follow(source, film, parts, numbers, reference):
    sides = [(source, [part.source_box for part in parts]), (film, [part.film_box for part in parts])]
    with ThreadPoolExecutor() as pool:
        followed = list(pool.map(lambda side: track_boxes(*side, numbers, reference), sides))
        references = [choose_references(*motions) for motions in zip(*followed, strict=True)]
        from_references = list(
            pool.map(lambda side, motions: track_from_references(*side, numbers, motions, references), sides, followed)
        )
    motions = [
        measure_part(part, numbers, film.area.right, *measured)
        for part, *measured in zip(parts, references, *followed, *from_references, strict=True)
    ]
    pairs = [measure_pair(first.gap, second.gap) for first, second in combinations(motions, 2)]
    return BodyFollow(numbers, motions, pairs)
