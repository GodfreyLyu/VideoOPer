import numpy as np

MOST_FRAMES = 4


def severity_of_frames(gaps):
    return np.max([np.nan_to_num(gap.distances / gap.limit) for gap in gaps], axis=0)


def choose_worst_frames(follow, findings):
    worst_of_findings = [follow.numbers.index(found.worst_frame) for found in findings]
    worst_first = np.argsort(-severity_of_frames(follow.gaps), kind="stable")
    distance = max(1, len(follow.numbers) // (4 * MOST_FRAMES))
    chosen = []
    for position in [*worst_of_findings, *worst_first]:
        if len(chosen) < MOST_FRAMES and all(abs(position - other) >= distance for other in chosen):
            chosen.append(int(position))
    return sorted(chosen)


def choose_usual_frame(follow):
    is_measured = np.all([part.is_measured for part in follow.parts], axis=0)
    return int(np.argmin(np.where(is_measured, severity_of_frames(follow.gaps), np.inf)))


def choose_sheet_frames(follow, findings):
    return sorted({*choose_worst_frames(follow, findings), choose_usual_frame(follow)})


def worst_gap(follow, position):
    return max(follow.gaps, key=lambda gap: np.nan_to_num(gap.distances[position] / gap.limit))
