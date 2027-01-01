from dataclasses import dataclass
from functools import cached_property

import numpy as np

SOURCE_BODY = "source body"


@dataclass(frozen=True)
class Gap:
    part: str
    against: str
    numbers: list
    deviations: np.ndarray
    uncertainty: np.ndarray
    limit: float

    @property
    def name(self):
        return self.part if self.against == SOURCE_BODY else f"{self.part} and {self.against}"

    @cached_property
    def distances(self):
        return np.linalg.norm(self.deviations, axis=1)

    @cached_property
    def is_measured(self):
        return np.isfinite(self.distances)

    @property
    def is_over_limit(self):
        return self.distances > self.limit

    @property
    def is_clearly_over_limit(self):
        return self.distances - self.uncertainty > self.limit

    @property
    def unmeasured_frames(self):
        return [self.numbers[position] for position in np.flatnonzero(~self.is_measured)]

    @property
    def is_never_measured(self):
        return not self.is_measured.any()

    @property
    def largest(self):
        return float(np.nanmax(self.distances))

    @property
    def usual(self):
        return float(np.nanmedian(self.distances))

    @property
    def worst_frame(self):
        return self.numbers[int(np.nanargmax(self.distances))]
