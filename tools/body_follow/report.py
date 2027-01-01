import numpy as np

from body_follow.finding import (
    CLEAR,
    CLEAR_FRAMES,
    CLEAR_MISMATCH,
    JOINED_FRAMES,
    NOT_MEASURED,
    PASSES,
    UNCLEAR,
    choose_verdict,
)
from body_follow.frame_choice import choose_usual_frame
from body_follow.reference_tracking import MOST_REFERENCES
from shared.frame_numbers import describe_numbers
from shared.missing_values import missing_values_allowed
from shared.wording import counted

NEXT_STEP = {
    CLEAR_MISMATCH: "Look at the frames below on the sheet and in the film. Correct the film where it is wrong, or say "
    "why it may stay.",
    UNCLEAR: "Look at the frames below on the sheet and in the film, and decide by eye whether they pass.",
    PASSES: "Watch the film once at normal speed. Nothing has to be corrected for this check.",
}
NOT_CHECKED = (
    "Not checked: whether the motion looks natural. Turning and leaning move parts of a real body differently, so a "
    "small distance is normal. Smooth cloth gives few points to follow, and motion toward the camera hardly shows. "
    "Look at the sheet and watch the film at normal speed."
)


def list_names(findings):
    return ", ".join(dict.fromkeys(found.name for found in findings))


def describe_verdict(findings):
    verdict = choose_verdict(findings)
    if verdict == CLEAR_MISMATCH:
        return f"Clear mismatch: {list_names(found for found in findings if found.kind == CLEAR)}"
    if verdict == UNCLEAR:
        return f"Unclear: {list_names(findings)}"
    return "Passes: every part follows the source body"


def describe_next_step(follow, findings):
    next_step = NEXT_STEP[choose_verdict(findings)]
    if all(found.kind == NOT_MEASURED for found in findings):
        return f"Next: {next_step}"
    usual_frame = follow.numbers[choose_usual_frame(follow)]
    return (
        f"Next: First compare frame {usual_frame}, the usual one, with the source on the sheet. When most of the checked "
        "frames are wrong, their place counts as the usual one and the frames below may be the good ones, so check the "
        f"whole film and not an excerpt. {next_step}"
    )


def describe_direction(found):
    across = f"{abs(found.right):.0f} px {'right' if found.right > 0 else 'left'}"
    along = f"{abs(found.down):.0f} px {'down' if found.down > 0 else 'up'}"
    shown = [text for text, amount in ((across, found.right), (along, found.down)) if round(abs(amount)) > 0]
    return " and ".join(shown)


def describe_frames(found, seconds=None):
    frames = describe_numbers(range(found.first_frame, found.last_frame + 1))
    text = f"{'frame' if found.first_frame == found.last_frame else 'frames'} {frames}"
    if not seconds:
        return text
    return f"{text}, {seconds[found.first_frame]:.1f} to {seconds[found.last_frame]:.1f} s of the film"


def describe_finding(found, seconds):
    place = f"**{found.kind.capitalize()}: {found.name}, {describe_frames(found, seconds)}.**"
    if found.kind == NOT_MEASURED:
        return f"{place} Not every frame could be followed here, so nothing is proven."
    return (
        f"{place} In frame {found.worst_frame} the {found.part} is {describe_direction(found)} from its usual "
        f"place against the {found.against}: {found.distance:.1f} px, give or take {found.uncertainty:.1f}, limit "
        f"{found.limit:g}. Over the limit in {counted(found.frames_over_limit, 'frame')}."
    )


def describe_findings(findings, seconds):
    lines = [f"{place}. {describe_finding(found, seconds)}" for place, found in enumerate(findings, 1)]
    return [*lines, ""] if lines else []


def describe_largest(gap):
    return "not measured" if gap.is_never_measured else f"{gap.largest:.1f} px in frame {gap.worst_frame}"


def gap_cells(gap):
    usual = "" if gap.is_never_measured else f"{gap.usual:.1f} px"
    return [gap.name, describe_largest(gap), usual, f"{gap.limit:g} px"]


def table_row(cells):
    return f"| {' | '.join(cells)} |"


def table(headers, rows):
    return [table_row(headers), table_row(["---"] * len(headers)), *map(table_row, rows), ""]


def describe_source_motion(motion):
    with missing_values_allowed():
        largest = np.nanmax(np.linalg.norm(motion.source_shifts, axis=1))
    return f"{largest:.1f} px" if np.isfinite(largest) else "not measured"


GAP_HEADERS = ["Largest distance", "Usual", "Limit"]


def part_table(follow):
    rows = [
        [
            *gap_cells(motion.gap),
            describe_source_motion(motion),
            describe_numbers(motion.gap.unmeasured_frames) or "none",
        ]
        for motion in follow.motions
    ]
    return table(["Part against the source", *GAP_HEADERS, "Source moves up to", "Frames not measured"], rows)


def pair_table(follow):
    if not follow.pairs:
        return []
    return table(["Parts against each other", *GAP_HEADERS], map(gap_cells, follow.pairs))


def describe_predicted_parts(follow):
    names = [motion.part.name for motion in follow.motions if motion.part.is_predicted]
    if not names:
        return []
    return [f"- Predicted from another area of the source, so less certain and with a wider limit: {', '.join(names)}"]


def report_lines(source_name, film_name, follow, findings, reference, sheet_frames, seconds):
    return [
        f"# {describe_verdict(findings)}",
        "",
        describe_next_step(follow, findings),
        "",
        *describe_findings(findings, seconds),
        f"Checked: {film_name} against {source_name}, frames {follow.numbers[0]} to {follow.numbers[-1]}. "
        f"[sheet.jpg](sheet.jpg) shows frames {', '.join(map(str, sheet_frames))}. All numbers are in `follow.json`.",
        "",
        *part_table(follow),
        *pair_table(follow),
        f"- The boxes fit in frame {reference}. Every part is followed from up to {MOST_REFERENCES} frames spread over "
        "the film. The distance is the middle of what they say, the uncertainty how far the most different one is off",
        "- Distances are pixels of the film, counted from the usual place of a part against the source, its median over "
        "all frames, so two frames can lie up to twice the limit apart unnoticed",
        f"- Clear: over the limit by more than the uncertainty in at least {CLEAR_FRAMES} frames. Everything else over "
        f"the limit is unclear. Frames over the limit with at most {JOINED_FRAMES} others between them are one finding",
        "- Two parts are named against each other only in frames where neither is over its own limit",
        "- Not measured: most of these frames lost the part, or the uncertainty is larger than the limit and the part is "
        "not clearly over it",
        *describe_predicted_parts(follow),
        "",
        NOT_CHECKED,
    ]
