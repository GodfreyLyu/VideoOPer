from dataclasses import dataclass
from itertools import combinations

import numpy as np

from body_follow.gap import SOURCE_BODY

CLEAR_FRAMES = 5
JOINED_FRAMES = 15
CLEAR, UNCLEAR, NOT_MEASURED = "clear", "unclear", "not measured"
KINDS_WORST_FIRST = (CLEAR, UNCLEAR, NOT_MEASURED)
CLEAR_MISMATCH, PASSES = "clear mismatch", "passes"


@dataclass(frozen=True)
class Finding:
    kind: str
    part: str
    first_frame: int
    last_frame: int
    worst_frame: int
    against: str | None = None
    distance: float | None = None
    uncertainty: float | None = None
    limit: float | None = None
    right: float | None = None
    down: float | None = None
    frames_over_limit: int = 0

    @property
    def name(self):
        return self.part if self.against in (None, SOURCE_BODY) else f"{self.part} and {self.against}"

    @property
    def order(self):
        return KINDS_WORST_FIRST.index(self.kind), -(self.distance / self.limit if self.limit else 0), self.first_frame


def joined_ranges(flags, is_measured):
    positions = np.flatnonzero(flags)
    frames_between = np.diff(np.cumsum(is_measured)[positions]) - 1
    starts = np.flatnonzero(frames_between > JOINED_FRAMES) + 1
    return [slice(part[0], part[-1] + 1) for part in np.split(positions, starts) if len(part)]


def describe_range(gap, is_over_limit, frames):
    worst = frames.start + int(np.argmax(np.where(is_over_limit, gap.distances, 0)[frames]))
    is_clear = (is_over_limit & gap.is_clearly_over_limit)[frames].sum() >= CLEAR_FRAMES
    right, down = gap.deviations[worst]
    return Finding(
        CLEAR if is_clear else UNCLEAR,
        gap.part,
        gap.numbers[frames.start],
        gap.numbers[frames.stop - 1],
        gap.numbers[worst],
        gap.against,
        float(gap.distances[worst]),
        float(gap.uncertainty[worst]),
        gap.limit,
        float(right),
        float(down),
        int(is_over_limit[frames].sum()),
    )


def describe_ranges(gap, is_over_limit):
    return [describe_range(gap, is_over_limit, frames) for frames in joined_ranges(is_over_limit, gap.is_measured)]


def find_coming_apart(pair, first, second):
    return describe_ranges(pair, pair.is_over_limit & ~first.is_over_limit & ~second.is_over_limit)


def find_unmeasured(parts):
    numbers = parts[0].numbers
    is_any_missing = ~np.all([part.is_measured for part in parts], axis=0)
    findings = []
    for frames in joined_ranges(is_any_missing, np.ones(len(numbers))):
        missed = ", ".join(part.part for part in parts if not part.is_measured[frames].all())
        first, last = numbers[frames.start], numbers[frames.stop - 1]
        findings.append(Finding(NOT_MEASURED, missed, first, last, numbers[(frames.start + frames.stop) // 2]))
    return findings


def list_findings(follow):
    findings = find_unmeasured(follow.parts)
    for part in follow.parts:
        findings += describe_ranges(part, part.is_over_limit)
    for pair, its_parts in zip(follow.pairs, combinations(follow.parts, 2), strict=True):
        findings += find_coming_apart(pair, *its_parts)
    return sorted(findings, key=lambda found: found.order)


def choose_verdict(findings):
    if any(found.kind == CLEAR for found in findings):
        return CLEAR_MISMATCH
    return UNCLEAR if findings else PASSES
