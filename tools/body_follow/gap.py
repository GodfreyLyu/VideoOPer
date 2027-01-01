from dataclasses import dataclass
from functools import cached_property

import numpy as np

LASTING_FRAMES = 3
LARGEST_SHARE_OF_STRAY_FRAMES = 0.03
LEAST_MEASURED_SHARE = 0.5


def find_longest_run(flags):
    longest, length, end = 0, 0, 0
    for position, flag in enumerate(flags):
        length = length + 1 if flag else 0
        if length > longest:
            longest, end = length, position + 1
    return range(end - longest, end)


@dataclass(frozen=True)
class Gap:
    name: str
    numbers: list
    distances: np.ndarray
    limit: float

    @cached_property
    def is_measured(self):
        return np.isfinite(self.distances)

    @cached_property
    def is_over_limit(self):
        return self.distances > self.limit

    def frames_where(self, flags):
        return [self.numbers[position] for position in np.flatnonzero(flags)]

    @property
    def unmeasured_frames(self):
        return self.frames_where(~self.is_measured)

    @property
    def frames_over_limit(self):
        return self.frames_where(self.is_over_limit)

    @property
    def is_never_measured(self):
        return not self.is_measured.any()

    @property
    def is_hardly_measured(self):
        return self.is_measured.mean() < LEAST_MEASURED_SHARE

    @property
    def most_stray_frames(self):
        return max(LASTING_FRAMES - 1, LARGEST_SHARE_OF_STRAY_FRAMES * self.is_measured.sum())

    @property
    def is_lasting(self):
        over_limit = self.is_over_limit[self.is_measured]
        return len(find_longest_run(over_limit)) >= LASTING_FRAMES or over_limit.sum() > self.most_stray_frames

    @property
    def largest(self):
        return float(np.nanmax(self.distances))

    @property
    def usual(self):
        return float(np.nanmedian(self.distances))

    @property
    def worst_frame(self):
        return self.numbers[int(np.nanargmax(self.distances))]
