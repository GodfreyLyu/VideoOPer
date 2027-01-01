import numpy as np

from body_follow.gap import LARGEST_SHARE_OF_STRAY_FRAMES, LASTING_FRAMES
from shared.frame_numbers import describe_numbers
from shared.missing_values import missing_values_allowed
from shared.wording import counted

NOT_CHECKED = (
    "Not checked: whether the motion looks natural. Turning and leaning move parts of a real body differently, so a "
    "small distance is normal. Smooth cloth gives few points to follow, and motion toward the camera hardly shows. "
    "Look at the sheet and watch the film at normal speed."
)


def names_of(gaps):
    return ", ".join(gap.name for gap in gaps)


def describe_problems(follow):
    return [
        f"**{problem}: {names_of(lasting)}. Look here first.**"
        for problem, gaps in (("Does not follow the body", follow.parts), ("Comes apart", follow.pairs))
        if (lasting := [gap for gap in gaps if gap.is_lasting])
    ]


def describe_hardly_measured(follow):
    hardly_measured = [gap for gap in follow.parts if gap.is_hardly_measured]
    if not hardly_measured:
        return []
    return [
        f"**Hardly measured, so nothing is proven: {names_of(hardly_measured)}. Check by eye or choose a new box.**"
    ]


def describe_frames_without_problem(follow, unmeasured):
    frames = counted(len(follow.numbers), "frame")
    over_limit = {number for gap in follow.gaps for number in gap.frames_over_limit}
    if over_limit:
        numbers = describe_numbers(over_limit)
        return f"**No lasting gap, but over the limit in {len(over_limit)} of {frames}: {numbers}. Look there.**"
    if unmeasured:
        return "**Every part follows the body where it was measured.**"
    return f"**Every part follows the body in all {frames}.**"


def headline(follow):
    unmeasured = {number for gap in follow.parts for number in gap.unmeasured_frames}
    problems = [*describe_problems(follow), *describe_hardly_measured(follow)]
    lines = problems or [describe_frames_without_problem(follow, unmeasured)]
    return [*lines, f"Not every part was measured in {describe_numbers(unmeasured)}."] if unmeasured else lines


def describe_largest(gap):
    return "not measured" if gap.is_never_measured else f"{gap.largest:.1f} px in frame {gap.worst_frame}"


def gap_cells(gap):
    usual = "" if gap.is_never_measured else f"{gap.usual:.1f} px"
    over_limit, unmeasured = [
        describe_numbers(numbers) or "none" for numbers in (gap.frames_over_limit, gap.unmeasured_frames)
    ]
    over_limit = f"**{over_limit}**" if gap.is_lasting else over_limit
    return [describe_largest(gap), usual, f"{gap.limit:g} px", over_limit, unmeasured]


def table_row(cells):
    return f"| {' | '.join(cells)} |"


def table(headers, rows):
    return [table_row(headers), table_row(["---"] * len(headers)), *map(table_row, rows), ""]


def describe_source_motion(motion):
    with missing_values_allowed():
        largest = np.nanmax(np.linalg.norm(motion.source_shifts, axis=1))
    return f"{largest:.1f} px" if np.isfinite(largest) else "not measured"


GAP_HEADERS = ["Largest distance", "Usual", "Limit", "Frames over the limit", "Not measured"]


def part_table(follow):
    rows = [
        [gap.name, describe_source_motion(motion), *gap_cells(gap)]
        for gap, motion in zip(follow.parts, follow.motions, strict=True)
    ]
    return table(["Part against the source", "Source moves up to", *GAP_HEADERS], rows)


def pair_table(follow):
    if not follow.pairs:
        return []
    return table(["Parts against each other", *GAP_HEADERS], [[gap.name, *gap_cells(gap)] for gap in follow.pairs])


def describe_predicted_parts(follow):
    names = [motion.part.name for motion in follow.motions if motion.part.is_predicted]
    if not names:
        return []
    return [f"- Predicted from another area of the source, so less certain and with a wider limit: {', '.join(names)}"]


def report_lines(source_name, film_name, follow, reference, sheet_frames):
    return [
        f"# Body follow check: {film_name} against {source_name}",
        "",
        *headline(follow),
        "",
        *part_table(follow),
        *pair_table(follow),
        f"[sheet.jpg](sheet.jpg) shows the worst frames and a usual one: {', '.join(map(str, sheet_frames))}. "
        "All numbers are in `follow.json`.",
        "",
        f"- The boxes fit in frame {reference}. Distances are pixels of the film, counted from the usual place of a part "
        "against the source, its median over all frames, so two frames can lie up to twice the limit apart unnoticed",
        f"- Bold frames are a lasting gap: {LASTING_FRAMES} measured frames in a row over the limit, or more than "
        f"{LARGEST_SHARE_OF_STRAY_FRAMES:.0%} of the measured frames",
        *describe_predicted_parts(follow),
        "",
        NOT_CHECKED,
    ]
