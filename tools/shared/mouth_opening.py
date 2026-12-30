import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from shared.missing_values import missing_values_allowed

SMALLEST_EYE_SHARE = 1 / 60
MEDIAN_FRAMES = 3
AVERAGE_FRAMES = 3
LONGEST_FILLED_GAP = 3


def center_of(points):
    return np.array(points, float)[:, :2].mean(0)


def has_eyes_and_mouth(face):
    return all(face.get(name) for name in ("le", "re", "mouth"))


def lip_chains(points):
    first, last = sorted((int(points[:, 0].argmin()), int(points[:, 0].argmax())))
    return points[first : last + 1], np.concatenate([points[last:], points[: first + 1]])


def height_at(chain, across):
    order = np.argsort(chain[:, 0])
    return float(np.interp(across, chain[order, 0], chain[order, 1]))


def gap_between_lips(points):
    if len(points) < 3 or np.ptp(points[:, 0]) == 0:
        return np.nan
    middle = points[:, 0].min() + np.ptp(points[:, 0]) / 2
    one_lip, other_lip = lip_chains(points)
    return abs(height_at(one_lip, middle) - height_at(other_lip, middle))


def mouth_opening(face, picture_width):
    if not has_eyes_and_mouth(face):
        return np.nan
    across = center_of(face["re"]) - center_of(face["le"])
    eye_distance = float(np.hypot(*across))
    if eye_distance < SMALLEST_EYE_SHARE * picture_width:
        return np.nan
    axes = np.array([across, [-across[1], across[0]]]) / eye_distance
    return gap_between_lips(np.array(face["mouth"], float)[:, :2] @ axes.T) / eye_distance


def largest_face(people):
    faces = people.get("faces") or []
    return max(faces, key=lambda face: face["box"][2]) if faces else {}


def mouth_opening_per_frame(people_per_frame, picture_width):
    return np.array([mouth_opening(largest_face(people), picture_width) for people in people_per_frame], float)


def combine_over_window(values, size, combine):
    windows = sliding_window_view(np.pad(values, size // 2, mode="edge"), size)
    with missing_values_allowed():
        combined = combine(windows, axis=1)
    combined[np.isnan(values)] = np.nan
    return combined


def missing_runs(missing):
    edges = np.diff(np.concatenate([[0], missing.astype(int), [0]]))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def fill_short_gaps(values, longest_gap):
    filled = values.copy()
    known = np.flatnonzero(~np.isnan(values))
    for first, end in missing_runs(np.isnan(values)):
        if 0 < first and end < len(values) and end - first <= longest_gap:
            filled[first:end] = np.interp(np.arange(first, end), known, values[known])
    return filled


def smooth_mouth_opening(values):
    smoothed = combine_over_window(
        combine_over_window(np.asarray(values, float), MEDIAN_FRAMES, np.nanmedian), AVERAGE_FRAMES, np.nanmean
    )
    return fill_short_gaps(smoothed, LONGEST_FILLED_GAP)


def mouth_opening_curve(people_per_frame, picture_width):
    return smooth_mouth_opening(mouth_opening_per_frame(people_per_frame, picture_width))
