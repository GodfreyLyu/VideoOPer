import numpy as np

from body_follow.gap import LASTING_FRAMES, find_longest_run

MOST_FRAMES = 4


def severity_of_frames(gaps):
    return np.max([np.nan_to_num(gap.distances / gap.limit) for gap in gaps], axis=0)


def middle_of_unmeasured_stretch(parts):
    longest = max((find_longest_run(~part.is_measured) for part in parts), key=len)
    return [longest[len(longest) // 2]] if len(longest) >= LASTING_FRAMES else []


def choose_worst_frames(follow):
    worst_first = np.argsort(-severity_of_frames(follow.gaps), kind="stable")
    distance = max(1, len(follow.numbers) // (4 * MOST_FRAMES))
    chosen = []
    for position in [*middle_of_unmeasured_stretch(follow.parts), *worst_first]:
        if len(chosen) < MOST_FRAMES and all(abs(position - other) >= distance for other in chosen):
            chosen.append(int(position))
    return sorted(chosen)


def choose_usual_frame(follow):
    is_measured = np.all([part.is_measured for part in follow.parts], axis=0)
    return int(np.argmin(np.where(is_measured, severity_of_frames(follow.gaps), np.inf)))


def choose_sheet_frames(follow):
    return sorted({*choose_worst_frames(follow), choose_usual_frame(follow)})


def worst_gap(follow, position):
    return max(follow.gaps, key=lambda gap: np.nan_to_num(gap.distances[position] / gap.limit))
