import numpy as np

from clip_check.clip_frames import WRISTS, visible
from clip_check.suspects import flagged_ranges, index_of_largest
from shared.project_config import CONFIG

SUSPECT_X, SUSPECT_Y = CONFIG["qc"]["position_px"]
SUSPECT_DRIFT = CONFIG["qc"]["drift_px"]
SUSPECT_ONE_HAND = 90
WORTH_NAMING = 20
WRONG_PAIR = 260
FEWEST_MOMENTS = 5
CLIP_EDGE = 1.2
MISSING = np.array([np.nan, np.nan])


def distance(offset):
    return np.hypot(*offset)


def pair_two_hands(source_wrists, clip_wrists):
    same_order, swapped = clip_wrists - source_wrists, clip_wrists[::-1] - source_wrists
    offsets = min((same_order, swapped), key=lambda offsets: distance(offsets.T).sum())
    return sorted(offsets, key=distance)


def closest_pair(source_wrists, clip_wrists):
    return min((new - old for old in source_wrists for new in clip_wrists), key=distance)


def pair_wrists(source_wrists, clip_wrists):
    source_wrists, clip_wrists = visible(source_wrists), visible(clip_wrists)
    if not len(source_wrists) or not len(clip_wrists):
        return MISSING, MISSING
    if len(source_wrists) == len(clip_wrists) == 2:
        closest, other = pair_two_hands(source_wrists, clip_wrists)
    else:
        closest, other = closest_pair(source_wrists, clip_wrists), MISSING
    return [offset if distance(offset) < WRONG_PAIR else MISSING for offset in (closest, other)]


def wrist_offsets(source_wrists, clip_wrists):
    pairs = [pair_wrists(old, new) for old, new in zip(source_wrists, clip_wrists, strict=True)]
    closest, other = [np.stack(offsets) for offsets in zip(*pairs, strict=True)]
    steady = np.stack([np.nanmedian(closest[max(0, i - 1) : i + 2], 0) for i in range(len(closest))])
    return steady, other


def describe_offset(offset):
    right, down = offset
    words = []
    if abs(right) > WORTH_NAMING:
        words.append(f"{abs(right):.0f} px {'right' if right > 0 else 'left'}")
    if abs(down) > WORTH_NAMING:
        words.append(f"{abs(down):.0f} px {'down' if down > 0 else 'up'}")
    return " and ".join(words)


def report_misplaced_hands(times, offsets, misplaced, suspects):
    for first, last in flagged_ranges(misplaced, times, 0.3):
        worst = index_of_largest(distance(offsets.T), first, last)
        suspects.add(
            times[first],
            times[last],
            times[worst],
            "position",
            "hands land in a different place, up to " + describe_offset(offsets[worst]),
            1 + distance(offsets[worst]) / 60,
            "high" if times[last] - times[first] >= 0.6 else "medium",
        )


def report_one_misplaced_hand(times, other_offsets, misplaced, suspects):
    distances = distance(np.nan_to_num(other_offsets).T)
    for first, last in flagged_ranges((distances > SUSPECT_ONE_HAND) & ~misplaced, times, 0.6):
        suspects.add(
            times[first],
            times[last],
            times[index_of_largest(distances, first, last)],
            "one hand",
            "one hand may be in a different place, or it is hidden and located badly. Look at the picture",
            1.2,
            "low",
        )


def measure_drift(times, offsets, duration):
    start = np.nanmedian(offsets[times < CLIP_EDGE], 0)
    end = np.nanmedian(offsets[times > duration - CLIP_EDGE], 0)
    result = {"wrist_offset_start_end_px": [np.nan_to_num(offset).round().tolist() for offset in (start, end)]}
    if distance(end - start) > SUSPECT_DRIFT:
        result["drift"] = True
    return result


def compare_hand_position(times, source_joints, clip_joints, duration, suspects):
    offsets, other_offsets = wrist_offsets(source_joints[:, WRISTS], clip_joints[:, WRISTS])
    seen = ~np.isnan(offsets[:, 0])
    result = {"wrist_seen_share": round(float(seen.mean()), 2)}
    if seen.sum() <= FEWEST_MOMENTS:
        return result
    result["wrist_offset_px"] = np.nanmedian(offsets, 0).round().tolist()
    known_offsets = np.nan_to_num(offsets)
    misplaced = (abs(known_offsets[:, 0]) > SUSPECT_X) | (abs(known_offsets[:, 1]) > SUSPECT_Y)
    report_misplaced_hands(times, known_offsets, misplaced, suspects)
    report_one_misplaced_hand(times, other_offsets, misplaced, suspects)
    return result | measure_drift(times, offsets, duration)
