from shared.frame_numbers import describe_numbers
from shared.wording import counted

ROWS = 20
LEAST_SHARE_JUDGED = 0.5
NOT_CHECKED = (
    "Not checked: faults that last longer than two frames, an outline that is steadily wrong, soft edges that flicker "
    "only a little, and places that are smaller than the limit or thinner than about 3 pixels of a film 720 wide. "
    "Look at the sheet and watch the film at normal speed."
)


def frames_with_outline(masks, check):
    return set(masks.numbers) - {*masks.unjudged_numbers, *check.empty_frames, *check.full_frames}


def describe_lost_masks(check):
    return [
        f"The mask is {state} in {describe_numbers(frames)}."
        for state, frames in (("empty", check.empty_frames), ("full", check.full_frames))
        if frames
    ]


def describe_nothing_found(masks, check):
    judged, total = len(frames_with_outline(masks, check)), len(masks.numbers)
    if not judged:
        return "Nothing was checked: no mask that can be judged shows an outline."
    if judged < LEAST_SHARE_JUDGED * total:
        return f"Hardly checked: only {judged} of {total} masks can be judged and show an outline. Nothing found."
    place = "No other place" if check.empty_frames or check.full_frames else "No place"
    return f"{place} is wrong for only one or two frames, in {counted(judged, 'judged frame')}."


def describe_findings(masks, check):
    if check.faults:
        frames = {frame for flash in check.faults for frame in flash.frames}
        places = counted(len(check.faults), "place")
        return f"Wrong for only one or two frames: {places} in {counted(len(frames), 'frame')}. Look here first."
    if check.possible_motions:
        return f"No certain fault, but {counted(len(check.possible_motions), 'place')} to look at, see below."
    return describe_nothing_found(masks, check)


def headline(masks, check):
    return f"**{' '.join([*describe_lost_masks(check), describe_findings(masks, check)])}**"


def fault_row(flash):
    worst = flash.worst
    left, top, width, height = worst.box
    place = f"x {left} to {left + width}, y {top} to {top + height}"
    return f"| {describe_numbers(flash.frames)} | {worst.kind} | {place} | {worst.area} px | {worst.strength:.0%} |"


def fault_table(faults):
    if not faults:
        return []
    header = "| Frames | What | Place | Size | Strength |"
    lines = [header, "| --- | --- | --- | --- | --- |", *map(fault_row, faults[:ROWS]), ""]
    left_out = len(faults) - ROWS
    return [*lines, f"Left out here, less visible: {counted(left_out, 'place')}.", ""] if left_out > 0 else lines


def describe_possible_motions(flashes, has_film):
    if not flashes:
        return []
    worst = flashes[0].worst
    advice = "" if has_film else ". Give the pictures the masks were made from as `--film` to tell them apart"
    return [
        f"- Fast motion or a fault, because the outline around it moves too: {counted(len(flashes), 'place')}. "
        f"The most visible one: frame {worst.frame}, {worst.area} px at {worst.box[:2]}. "
        f"All are in `outline.json` under `faults_or_motion`{advice}"
    ]


def describe_frames(masks):
    lines = [
        f"- Checked {counted(len(masks.numbers), 'mask')}, frames {masks.numbers[0]} to {masks.numbers[-1]}. "
        f"Not judged, because a neighbor is missing: {describe_numbers(masks.unjudged_numbers)}. "
        "Right next to them only faults of a single frame are found"
    ]
    if masks.missing_numbers:
        lines.append(f"- There is no mask for {describe_numbers(masks.missing_numbers)}")
    return lines


def report_lines(name, masks, check, has_sheet, has_film):
    sheet = "Contact sheet: [sheet.jpg](sheet.jpg). " if has_sheet else ""
    return [
        f"# Outline check: {name}",
        "",
        headline(masks, check),
        "",
        *fault_table(check.faults),
        f"{sheet}All numbers are in `outline.json`.",
        "",
        *describe_possible_motions(check.possible_motions, has_film),
        *describe_frames(masks),
        "",
        NOT_CHECKED,
    ]
