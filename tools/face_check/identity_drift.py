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
    def lowest_similarity_to_start(self):
        return float(median_over_window(self.to_start).min())


def median_over_window(values):
    half = WINDOW // 2
    return np.array([np.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))])


def start_vector(vectors):
    middle = np.median(vectors[:WINDOW], 0)
    return middle / np.linalg.norm(middle)


def similarity_to_start_of_angle(vectors, groups):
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


def find_drops_in_group(times, values, groups, group):
    runs = split_into_runs(np.flatnonzero(groups == group))
    return [drop for run in runs for drop in find_drops(times[run], values[run])]


def measure_decline(values, drops):
    total = np.median(values[:WINDOW]) - np.median(values[-WINDOW:])
    return max(0.0, float(total) - sum(size for _, size in drops))


def groups_with_enough_frames(groups):
    return [group for group in sorted(set(groups)) if np.count_nonzero(groups == group) >= 2 * WINDOW]


def measure_changes(times, to_start, groups):
    judged = groups_with_enough_frames(groups)
    if not judged:
        return [], None
    drops = {group: find_drops_in_group(times, to_start, groups, group) for group in judged}
    decline = max(measure_decline(to_start[groups == group], drops[group]) for group in judged)
    return sorted(drop for found in drops.values() for drop in found), decline


def measure_drift(times, vectors, groups):
    if not len(vectors):
        return None
    times, groups = np.asarray(times, float), np.asarray(groups)
    to_start = similarity_to_start_of_angle(vectors, groups)
    drops, decline = measure_changes(times, to_start, groups)
    return IdentityDrift(times, to_start, similarity_to_previous(vectors), drops, decline)
