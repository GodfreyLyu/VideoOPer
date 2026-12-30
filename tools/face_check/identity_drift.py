from dataclasses import dataclass

import numpy as np

from shared.project_config import CONFIG

DROP = CONFIG["face"]["identity"]["drop"]
WINDOW = 5


@dataclass
class IdentityDrift:
    times: np.ndarray
    to_start: np.ndarray
    to_previous: np.ndarray
    drops: list
    decline: float | None

    @property
    def lowest(self):
        return float(smooth(self.to_start).min())


def smooth(values):
    half = WINDOW // 2
    return np.array([np.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))])


def start_vector(vectors):
    middle = np.median(vectors[:WINDOW], 0)
    return middle / np.linalg.norm(middle)


def similarity_to_start_of_angle(vectors, groups):
    groups = np.asarray(groups)
    starts = {group: start_vector(vectors[groups == group]) for group in set(groups)}
    return np.array([vector @ starts[group] for vector, group in zip(vectors, groups, strict=True)])


def similarity_to_previous(vectors):
    return np.r_[np.nan, (vectors[1:] * vectors[:-1]).sum(1)]


def steps_between_windows(values):
    ends = range(WINDOW, len(values) - WINDOW + 1)
    return np.array([np.median(values[i : i + WINDOW]) - np.median(values[i - WINDOW : i]) for i in ends])


def split_into_runs(positions):
    return np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1) if len(positions) else []


def find_drops(times, values):
    steps = steps_between_windows(values)
    runs = split_into_runs(np.flatnonzero(steps < -DROP))
    return [(float(times[run[len(run) // 2] + WINDOW]), float(-steps[run].min())) for run in runs]


def measure_decline(values, drops):
    total = np.median(values[:WINDOW]) - np.median(values[-WINDOW:])
    return max(0.0, float(total) - sum(size for _, size in drops))


def measure_drift(times, vectors, groups):
    if not len(vectors):
        return None
    times, to_start = np.asarray(times, float), similarity_to_start_of_angle(vectors, groups)
    to_previous = similarity_to_previous(vectors)
    if len(vectors) < 2 * WINDOW:
        return IdentityDrift(times, to_start, to_previous, [], None)
    drops = find_drops(times, to_start)
    return IdentityDrift(times, to_start, to_previous, drops, measure_decline(to_start, drops))
