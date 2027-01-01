from dataclasses import dataclass
from itertools import pairwise

import numpy as np

COVERED_FROM = 128
LARGEST_STEADY_CHANGE = 0.01


@dataclass(frozen=True)
class Coverage:
    frame: int
    share: float


@dataclass(frozen=True)
class Jump:
    frame: int
    change: float


def measure_coverage(number, mask):
    return Coverage(number, float(np.mean(mask >= COVERED_FROM)))


def frames_with_nothing(coverages):
    return [coverage.frame for coverage in coverages if not coverage.share]


def comparable_neighbors(coverages):
    return [
        (before, after)
        for before, after in pairwise(coverages)
        if after.frame == before.frame + 1 and before.share and after.share
    ]


def relative_change(before, after):
    return abs(after.share - before.share) / max(before.share, after.share)


def find_jumps(coverages):
    changes = [Jump(after.frame, relative_change(before, after)) for before, after in comparable_neighbors(coverages)]
    return [jump for jump in changes if jump.change > LARGEST_STEADY_CHANGE]
