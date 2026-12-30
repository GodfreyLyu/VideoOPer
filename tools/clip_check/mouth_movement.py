import numpy as np

from clip_check.clip_frames import shared_duration
from shared.curve_matching import correlation_by_shift, find_peak
from shared.measuring_canvas import CANVAS_WIDTH
from shared.mouth_opening import mouth_opening_curve
from shared.project_config import CONFIG
from shared.wording import late_or_early

LEAST_SEEN_SHARE = CONFIG["qc"]["lips_seen"]
LEAST_MATCH = CONFIG["qc"]["lips_match"]
SUSPECT_LAG = CONFIG["qc"]["lips_lag_s"]
STEPS_PER_SECOND = 30
SEARCH_STEPS = 15
LEAST_MOVEMENT = 0.02
STILL_MOUTH = "the mouth hardly moves in the clip, but it does in the source"


def mouth_on_grid(frames, grid):
    curve = mouth_opening_curve(frames.people, CANVAS_WIDTH)
    missing = np.isnan(curve)
    if missing.all():
        return np.full(len(grid), np.nan)
    values = np.interp(grid, frames.frame_times, np.where(missing, 0, curve))
    values[np.interp(grid, frames.frame_times, missing.astype(float)) > 0] = np.nan
    return values


def seen_shares(source_mouth, clip_mouth):
    seen = [np.isfinite(source_mouth), np.isfinite(clip_mouth)]
    return {
        "source": round(float(seen[0].mean()), 2),
        "clip": round(float(seen[1].mean()), 2),
        "both": round(float((seen[0] & seen[1]).mean()), 2),
    }


def reason_not_to_compare(source_mouth, clip_mouth):
    shares = seen_shares(source_mouth, clip_mouth)
    if shares["both"] < LEAST_SEEN_SHARE:
        return (
            f"a mouth is seen at the same moments in {shares['both']:.0%} of the time "
            f"(source {shares['source']:.0%}, clip {shares['clip']:.0%})"
        )
    if np.nanstd(source_mouth) < LEAST_MOVEMENT:
        return "the mouth hardly moves in the source"
    return None


def report_mouth_suspects(peak, duration, suspects):
    lag = peak.shift / STEPS_PER_SECOND
    if peak.height < LEAST_MATCH:
        text = f"the mouth opens and closes differently from the source (match {peak.height:.2f})"
        suspects.add(0, duration, duration / 2, "lips", text, 2, "medium")
    elif abs(lag) > SUSPECT_LAG:
        text = f"the mouth moves {late_or_early(lag, peak.at_search_limit)} against the source"
        suspects.add(0, duration, duration / 2, "lips", text, 1 + abs(lag) * 8, "medium")


def describe_match(peak):
    return {
        "match": round(peak.height, 2),
        "lag_s": round(peak.shift / STEPS_PER_SECOND, 3),
        "lag_at_search_limit": peak.at_search_limit,
    }


def compare_mouth_movement(source, clip, suspects):
    duration = shared_duration(source, clip)
    grid = np.arange(0, duration, 1 / STEPS_PER_SECOND)
    source_mouth, clip_mouth = mouth_on_grid(source, grid), mouth_on_grid(clip, grid)
    result = {"seen_share": seen_shares(source_mouth, clip_mouth)}
    reason = reason_not_to_compare(source_mouth, clip_mouth)
    if reason:
        return result | {"not_compared": reason}
    if np.nanstd(clip_mouth) < LEAST_MOVEMENT:
        suspects.add(0, duration, duration / 2, "lips", STILL_MOUTH, 2, "medium")
        return result | {"still": STILL_MOUTH}
    peak = find_peak(correlation_by_shift(source_mouth, clip_mouth, SEARCH_STEPS))
    if np.isnan(peak.height):
        return result | {"not_compared": "the mouth is seen at too few of the same moments"}
    report_mouth_suspects(peak, duration, suspects)
    return result | describe_match(peak)
