import numpy as np

from color_match.color_measuring import average_colors, patch_key
from color_match.grade_solver import is_missing


def first_patch(settings):
    return next(iter(settings["patches"]))


def color_text(colors, patch):
    return "/".join(f"{255 * value:.0f}" for value in colors[patch_key(patch)])


def hue_text(colors):
    return "—" if is_missing(colors["accent"]) else f"{colors['accent'][0]:.1f}"


def table_row(name, before, after, settings):
    patch = first_patch(settings)
    cells = [name, color_text(before, patch) if before else "", color_text(after, patch)]
    if settings["accent"]:
        cells += [hue_text(before) if before else "", hue_text(after)]
    return f"| {' | '.join(cells)} |"


def color_table(solution, settings):
    titles = ["Clip", f"{first_patch(settings)} RGB before", "After"]
    if settings["accent"]:
        titles += [f"{settings['accent']['name']} hue before", "After"]
    rows = [
        table_row(name, average_colors(before), average_colors(solution.after[name]), settings)
        for name, before in solution.before.items()
    ]
    target = table_row("Target", None, solution.target, settings)
    return [f"| {' | '.join(titles)} |", f"| {' | '.join(['---'] * len(titles))} |", *rows, target]


def gap_between_clips(measured, item, channel):
    values = np.array([half[item] for halves in measured.values() for half in halves])[:, channel]
    return float(np.nanmax(values) - np.nanmin(values))


def accent_was_found(measured):
    return not all(is_missing(half["accent"]) for halves in measured.values() for half in halves)


def describe_gaps(solution, settings):
    if len(solution.before) < 2:
        return []
    patch = first_patch(settings)
    measured = (solution.before, solution.after)
    before, after = [255 * gap_between_clips(colors, patch_key(patch), 1) for colors in measured]
    text = f"Between clips, the brightness gap at {patch} went from {before:.0f} to {after:.0f} levels"
    if settings["accent"] and accent_was_found(solution.before):
        before, after = [gap_between_clips(colors, "accent", 0) for colors in measured]
        text += f", and the hue gap of {settings['accent']['name']} from {before:.1f} to {after:.1f} degrees"
    return [text + ".", ""]


def list_notes(notes):
    return ["Watch out for", "", *(f"- {note}" for note in dict.fromkeys(notes)), ""] if notes else []


def report_lines(target_name, reference, solution, settings):
    return [
        f"# Color match: {target_name}",
        "",
        f"Reference: {reference or 'none given, using the average of all clips weighted by length'}",
        "",
        *color_table(solution, settings),
        "",
        *describe_gaps(solution, settings),
        *list_notes(solution.notes),
        "Before and after: [board.jpg](board.jpg). Check that hands, skin and the edges of objects look natural.",
    ]
