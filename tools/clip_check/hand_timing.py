import cv2
import numpy as np

from clip_check.clip_frames import shared_duration
from clip_check.hand_area import pixels_in_area
from clip_check.suspects import flagged_ranges, index_of_largest
from shared.project_config import CONFIG

SUSPECT_LAG = CONFIG["qc"]["lag_s"]
READABLE_MATCH = 0.70
LEAST_GAIN = 0.04
LEAST_GAIN_AT_SEARCH_LIMIT = 0.15
SEARCH_LIMIT = 0.295
STEPS_PER_SECOND = 120
SEARCH_STEPS = 36
HALF_WINDOW = 0.8


def smooth_curve(values, sigma):
    row = np.asarray(values, np.float64).reshape(1, -1)
    return cv2.GaussianBlur(row, (0, 0), sigma, borderType=cv2.BORDER_REFLECT).ravel()


def even_out_brightness(pixels):
    return (pixels - pixels.mean(1, keepdims=True)) / (pixels.std(1, keepdims=True) + 1e-6)


def motion_curve(clip, hand_area, grid):
    pixels = even_out_brightness(pixels_in_area(clip.gray, hand_area))
    frame_length = clip.duration / clip.count
    speed = smooth_curve(abs(np.diff(pixels, axis=0)).mean(1) / frame_length, 1.1)
    return np.interp(grid, (np.arange(1, clip.count) - 0.5) * frame_length, speed)


def window_centers(duration):
    return np.arange(0.8, duration - 0.7, 0.2) if duration > 1.8 else np.array([duration / 2])


def measure_shift(source_motion, clip_motion, grid, center):
    window = (grid >= center - HALF_WINDOW) & (grid <= center + HALF_WINDOW)
    steps = range(-SEARCH_STEPS, SEARCH_STEPS + 1)
    matches = [
        float(
            np.corrcoef(source_motion[window], np.interp(grid[window] + step / STEPS_PER_SECOND, grid, clip_motion))[
                0, 1
            ]
        )
        for step in steps
    ]
    best = int(np.argmax(matches))
    return (best - SEARCH_STEPS) / STEPS_PER_SECOND, matches[best], matches[SEARCH_STEPS]


def report_shifted_hands(centers, shifts, matches, matches_without_shift, suspects):
    gain = matches - matches_without_shift
    at_search_limit = abs(shifts) >= SEARCH_LIMIT
    clearly_better = (gain >= LEAST_GAIN) & (~at_search_limit | (gain >= LEAST_GAIN_AT_SEARCH_LIMIT))
    shifted = (matches >= READABLE_MATCH) & (abs(shifts) >= SUSPECT_LAG - 0.004) & clearly_better
    for direction, word in ((1, "later"), (-1, "earlier")):
        for first, last in flagged_ranges(shifted & (shifts * direction > 0), centers):
            typical = abs(float(np.median(shifts[first : last + 1])))
            or_more = "or more " if at_search_limit[first : last + 1].any() else ""
            suspects.add(
                centers[first] - 0.4,
                centers[last] + 0.4,
                centers[index_of_largest(abs(shifts), first, last)],
                "timing",
                f"hands move about {typical:.2f} s {or_more}{word} than in the source",
                1 + typical * 8,
                "high" if last > first else "medium",
            )


def compare_hand_timing(source, clip, hand_area, suspects):
    duration = shared_duration(source, clip)
    grid = np.arange(0, duration, 1 / STEPS_PER_SECOND)
    source_motion, clip_motion = [motion_curve(frames, hand_area, grid) for frames in (source, clip)]
    centers = window_centers(duration)
    windows = np.array([measure_shift(source_motion, clip_motion, grid, center) for center in centers])
    shifts, matches, matches_without_shift = windows.T
    report_shifted_hands(centers, shifts, matches, matches_without_shift, suspects)
    readable = matches >= READABLE_MATCH
    return {
        "median_lag_s": round(float(np.median(shifts[readable])), 3) if readable.any() else None,
        "readable_share": round(float(readable.mean()), 2),
        "windows": [
            [round(float(center), 2), *np.round(window, 3).tolist()]
            for center, window in zip(centers, windows, strict=True)
        ],
    }
