from shared.frame_numbers import describe_numbers
from shared.wording import counted

NOT_CHECKED = (
    "Not checked: anything a mask leaves out, whether the changes look good, and the sound. "
    "Look at the sheet and watch the new version at normal speed."
)


def headline(changes):
    frames = counted(len(changes.whole_picture.frames), "frame")
    if not changes.protected:
        return "**No protected area was given, so this only lists what changed.**"
    if not changes.damaged:
        return f"**Every protected area is unchanged in all {frames}.**"
    names = ", ".join(area.name for area in changes.damaged)
    return f"**Changed although protected: {names}. Look here first.**"


def describe_worst(area):
    worst = area.worst
    return f"{worst.largest_difference:g} levels in frame {worst.frame} at {worst.worst_place}"


def protected_area_row(area):
    empty = describe_numbers(area.frames_without_area) or "none"
    if not area.changed:
        return f"| {area.name} | unchanged | | | {empty} |"
    frames = describe_numbers(change.frame for change in area.changed)
    return f"| {area.name} | **changed** | {frames} | {describe_worst(area)} | {empty} |"


def protected_area_table(areas):
    if not areas:
        return []
    header = "| Protected area | Result | Changed frames | Largest difference | Frames with an empty mask |"
    return [header, "| --- | --- | --- | --- | --- |", *map(protected_area_row, areas), ""]


def box_around_all(boxes):
    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, bottom = max(box[0] + box[2] for box in boxes), max(box[1] + box[3] for box in boxes)
    return left, top, right, bottom


def describe_whole_picture(area):
    if not area.changed:
        return ["- The two versions show the same picture in every frame"]
    left, top, right, bottom = box_around_all([change.box for change in area.changed])
    return [
        f"- Changed frames: {describe_numbers(change.frame for change in area.changed)}",
        f"- All changes lie within x {left} to {right} and y {top} to {bottom}",
        f"- Largest difference: {describe_worst(area)}",
    ]


def describe_rule(rule):
    if rule.is_exact:
        return "- Lossless pictures: a single pixel that differs by one level counts as a change"
    return (
        "- Encoded pictures: encoding alone changes every pixel a little, so only blocks that differ by more than "
        f"{rule.largest_allowed:g} levels on average count. Small changes can stay hidden. "
        "Compare lossless frames for proof"
    )


def report_lines(old_name, new_name, changes, rule):
    lines = [f"# Version comparison: {old_name} and {new_name}", "", headline(changes), ""]
    lines += protected_area_table(changes.protected)
    lines += ["Contact sheet: [sheet.jpg](sheet.jpg). All numbers are in `versions.json`.", "", "Whole picture", ""]
    lines += [*describe_whole_picture(changes.whole_picture), describe_rule(rule)]
    return [*lines, "", NOT_CHECKED]
