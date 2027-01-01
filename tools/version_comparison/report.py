import math

from shared.frame_numbers import describe_numbers
from shared.wording import counted

NOT_CHECKED = (
    "Not checked: anything a mask leaves out, whether the changes look good, and the sound. "
    "Look at the sheet and watch the new version at normal speed."
)


def names_of(areas):
    return ", ".join(area.name for area in areas)


def describe_damage(changes):
    damage = f"Changed although protected: {names_of(changes.damaged)}. Look here first."
    if not changes.partly_covered:
        return f"**{damage}**"
    partly = names_of(changes.partly_covered)
    return f"**{damage} Only partly checked, because the old picture does not cover all of: {partly}.**"


def headline(changes):
    frames = counted(len(changes.whole_picture.frames), "frame")
    if not changes.protected:
        return "**No protected area was given, so this only lists what changed.**"
    if changes.damaged:
        return describe_damage(changes)
    if changes.partly_covered:
        return (
            f"**Not proven: the old picture does not cover all of: {names_of(changes.partly_covered)}. "
            "No change was found in what could be compared.**"
        )
    return f"**Every protected area is unchanged in all {frames}.**"


def describe_worst(area):
    worst = area.worst
    return f"{worst.largest_difference:g} levels in frame {worst.frame} at {worst.worst_place}"


def protected_area_cells(area):
    empty = describe_numbers(area.frames_without_area) or "none"
    if not area.changed:
        result = "**partly checked**, no change found" if area.uncovered else "unchanged"
        return [area.name, result, "", "", empty]
    frames = describe_numbers(change.frame for change in area.changed)
    return [area.name, "**changed**", frames, describe_worst(area), empty]


def describe_uncovered(area):
    if not area.uncovered:
        return "none"
    uncovered, pixels = area.least_covered
    return f"frames {describe_numbers(area.uncovered)}, at worst {uncovered} of {pixels} pixels"


def table_row(cells):
    return "|" + "".join(f" {cell} |" if cell else " |" for cell in cells)


def protected_area_table(changes):
    if not changes.protected:
        return []
    headers = ["Protected area", "Result", "Changed frames", "Largest difference", "Frames with an empty mask"]
    rows = [protected_area_cells(area) for area in changes.protected]
    if changes.old_on_new:
        headers.append("Not covered by the old picture")
        rows = [[*row, describe_uncovered(area)] for row, area in zip(rows, changes.protected, strict=True)]
    return [table_row(headers), table_row(["---"] * len(headers)), *map(table_row, rows), ""]


def box_around_all(boxes):
    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, bottom = max(box[0] + box[2] for box in boxes), max(box[1] + box[3] for box in boxes)
    return left, top, right, bottom


def describe_covered_share(old_on_new):
    if old_on_new.covered.all():
        return "all of the new picture"
    left, top, right, bottom = old_on_new.covered_box
    share = math.floor(old_on_new.covered.mean() * 1000) / 10
    return f"{share:g}% of the new picture, x {left} to {right} and y {top} to {bottom}. The rest is not compared"


def describe_old_on_new(old_on_new):
    if not old_on_new:
        return []
    (width, height), place = old_on_new.old_size, old_on_new.place
    scaling = "scaled to {}x{}".format(*old_on_new.placed_size) if old_on_new.is_scaled else "not scaled"
    return [
        f"- Old picture of {width}x{height}, {scaling}, with its left top corner at ({place.left}, {place.top})",
        f"- It covers {describe_covered_share(old_on_new)}",
    ]


def describe_whole_picture(area, old_on_new):
    if not area.changed:
        where = "Where they can be compared, the" if old_on_new else "The"
        return [f"- {where} two versions show the same picture in every frame"]
    left, top, right, bottom = box_around_all([change.box for change in area.changed])
    return [
        f"- Changed frames: {describe_numbers(change.frame for change in area.changed)}",
        f"- All changes lie within x {left} to {right} and y {top} to {bottom}",
        f"- Largest difference: {describe_worst(area)}",
    ]


def describe_rule(rule, old_on_new):
    if rule.is_exact:
        return "- Lossless pictures: a single pixel that differs by one level counts as a change"
    if old_on_new and old_on_new.is_scaled:
        return (
            "- Scaled old picture: scaling alone changes every pixel a little, so only blocks that differ by more than "
            f"{rule.largest_allowed:g} levels on average count, also for lossless pictures. Small changes and shifts "
            "of about half a pixel or less can stay hidden"
        )
    return (
        "- Encoded pictures: encoding alone changes every pixel a little, so only blocks that differ by more than "
        f"{rule.largest_allowed:g} levels on average count. Small changes can stay hidden. "
        "Compare lossless frames for proof"
    )


def report_lines(old_name, new_name, changes, rule):
    lines = [f"# Version comparison: {old_name} and {new_name}", "", headline(changes), ""]
    lines += protected_area_table(changes)
    lines += ["Contact sheet: [sheet.jpg](sheet.jpg). All numbers are in `versions.json`.", "", "Whole picture", ""]
    lines += describe_old_on_new(changes.old_on_new)
    lines += describe_whole_picture(changes.whole_picture, changes.old_on_new)
    lines.append(describe_rule(rule, changes.old_on_new))
    return [*lines, "", NOT_CHECKED]
