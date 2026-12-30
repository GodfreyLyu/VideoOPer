from typing import NamedTuple

import numpy as np

FEWEST_PAIRS = 8
FLAT = 1e-9
SAME_PEAK_STEPS = 2


class Peak(NamedTuple):
    shift: float
    height: float
    second_height: float
    at_search_limit: bool = False


def correlation(first, second):
    both = np.isfinite(first) & np.isfinite(second)
    if both.sum() < FEWEST_PAIRS:
        return np.nan
    first, second = first[both], second[both]
    if first.std() < FLAT or second.std() < FLAT:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])


def overlapping_parts(first, second, shift):
    if shift >= 0:
        length = min(len(first), len(second) - shift)
        return first[:length], second[shift : shift + length]
    length = min(len(first) + shift, len(second))
    return first[-shift : -shift + length], second[:length]


def correlation_by_shift(first, second, largest_shift):
    shifts = range(-largest_shift, largest_shift + 1)
    return np.array([correlation(*overlapping_parts(first, second, shift)) for shift in shifts])


def peak_positions(values):
    padded = np.concatenate([[-np.inf], np.nan_to_num(values, nan=-np.inf), [-np.inf]])
    middle = padded[1:-1]
    return np.flatnonzero(np.isfinite(middle) & (middle > padded[:-2]) & (middle >= padded[2:]))


def offset_between_neighbors(values, index):
    if not 0 < index < len(values) - 1:
        return 0.0
    before, at, after = values[index - 1 : index + 2]
    bend = before - 2 * at + after
    if not np.isfinite(bend) or bend >= 0:
        return 0.0
    return float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5))


def second_peak_height(correlations, peaks, best):
    others = [peak for peak in peaks if abs(peak - best) > SAME_PEAK_STEPS]
    return float(max(correlations[others])) if others else np.nan


def find_peak(correlations):
    peaks = peak_positions(correlations)
    if not len(peaks):
        return Peak(np.nan, np.nan, np.nan)
    best = int(peaks[np.argmax(correlations[peaks])])
    largest_shift = len(correlations) // 2
    shift = best - largest_shift + offset_between_neighbors(correlations, best)
    at_limit = best in (0, len(correlations) - 1)
    return Peak(shift, float(correlations[best]), second_peak_height(correlations, peaks, best), at_limit)
