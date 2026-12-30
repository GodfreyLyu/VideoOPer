import numpy as np

from clip_check.clip_frames import shared_duration
from shared.curve_matching import correlation_by_shift, find_peak
from shared.mouth_opening import mouth_opening_curve
from shared.project_config import CONFIG

LEAST_SEEN_SHARE = CONFIG["qc"]["lips_seen"]
LEAST_MATCH = CONFIG["qc"]["lips_match"]
SUSPECT_LAG = CONFIG["qc"]["lips_lag_s"]
STEPS_PER_SECOND = 30
SEARCH_STEPS = 15
LEAST_MOVEMENT = 0.02


def mouth_on_grid(frames, grid):
    curve = mouth_opening_curve(frames.people)
    missing = np.isnan(curve)
    if missing.all():
        return np.full(len(grid), np.nan)
    values = np.interp(grid, frames.frame_times, np.where(missing, 0, curve))
    values[np.interp(grid, frames.frame_times, missing.astype(float)) > 0] = np.nan
    return values


def seen_share(curve):
    return round(float(np.isfinite(curve).mean()), 2)


def reason_not_to_compare(source_mouth, clip_mouth):
    shares = seen_share(source_mouth), seen_share(clip_mouth)
    if min(shares) < LEAST_SEEN_SHARE:
        return f"a mouth is seen in {shares[0]:.0%} of the source and {shares[1]:.0%} of the clip"
    if np.nanstd(source_mouth) < LEAST_MOVEMENT:
        return "the mouth hardly moves in the source"
    return None


def describe_lag(lag):
    return f"about {abs(lag):.2f} s {'later' if lag > 0 else 'earlier'} than in the source"


def report_mouth_suspects(match, lag, duration, suspects):
    if match < LEAST_MATCH:
        text = f"the mouth opens and closes differently from the source (match {match:.2f})"
        suspects.add(0, duration, duration / 2, "lips", text, 2, "medium")
    elif abs(lag) > SUSPECT_LAG:
        text = f"the mouth moves {describe_lag(lag)}"
        suspects.add(0, duration, duration / 2, "lips", text, 1 + abs(lag) * 8, "medium")


def compare_mouth_movement(source, clip, suspects):
    duration = shared_duration(source, clip)
    grid = np.arange(0, duration, 1 / STEPS_PER_SECOND)
    source_mouth, clip_mouth = mouth_on_grid(source, grid), mouth_on_grid(clip, grid)
    result = {"seen_share": [seen_share(source_mouth), seen_share(clip_mouth)]}
    reason = reason_not_to_compare(source_mouth, clip_mouth)
    if reason:
        return result | {"not_compared": reason}
    peak = find_peak(correlation_by_shift(source_mouth, clip_mouth, SEARCH_STEPS))
    if np.isnan(peak.height):
        return result | {"not_compared": "the mouth is seen at too few of the same moments"}
    lag = peak.shift / STEPS_PER_SECOND
    report_mouth_suspects(peak.height, lag, duration, suspects)
    return result | {"match": round(peak.height, 2), "lag_s": round(lag, 3)}
