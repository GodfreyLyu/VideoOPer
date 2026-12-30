from pathlib import Path

from film_join.lip_sync import describe_lip_sync
from film_join.mouth_alignment import describe_mouth_alignment
from film_join.seam_sheet import describe_seam

ADJUSTMENTS = {
    "ease_s": "ease",
    "dissolve_s": "dissolve",
    "lag": "timing",
    "move": "move",
    "scale": "scale",
    "trim": "trim",
    "gain": "gain",
    "tone": "own grade",
}


def describe_dialogue(loudness):
    if not loudness:
        return "No dialogue."
    return f"Dialogue {loudness.integrated:.1f} LUFS, peak {loudness.peak:.1f} dBFS."


def timeline_row(film, part):
    start, end = part.first_frame / film.fps, part.end_frame / film.fps
    source = f"{film.source_seconds(start):.2f}–{film.source_seconds(end):.2f}" if part.source else ""
    applied = ", ".join(word for item, word in ADJUSTMENTS.items() if part.settings.get(item))
    return f"| {start:.3f}–{end:.3f} | {part.name} | {Path(part.file).name} | {source} | {applied} |"


def film_overview(film, dialogue, lip_syncs):
    lines = [
        f"# Seams and joining: {film.config['episode']} {film.config['phase']}",
        "",
        f"{film.seconds:.3f} s, {film.frame_count} frames, {film.fps:g} fps. "
        f"The main part starts at {film.main_start_seconds:.3f} s. {describe_dialogue(dialogue.loudness)}",
        "",
        "| Film (s) | Part | Clip | Source (s) | Applied |",
        "| --- | --- | --- | --- | --- |",
        *(timeline_row(film, part) for part in film.parts),
        "",
    ]
    mouths = [describe_mouth_alignment(line.name, line.mouth) for line in dialogue.lines if line.mouth]
    if mouths:
        lines += [*mouths, ""]
    if lip_syncs:
        lines += [*(describe_lip_sync(name, sync) for name, sync in lip_syncs.items()), ""]
    return lines


def list_warnings(warnings):
    return [f"- Note: {warning}" for warning in warnings]


def seam_row(seam):
    start = f"| {seam['at_s']:.3f} | {seam['a']} to {seam['b']} |"
    if not seam["same"]:
        return f"{start}  | | | change of scene |"
    brightness = ", ".join(f"{change:+.1f}%" for change in seam["light_pct"])
    upper, middle = [f"{right:g}, {down:g}" for right, down in (seam["body_px"], seam["hand_px"])]
    return f"{start} {brightness} | {upper} | {middle} | {describe_seam(seam)} |"


def seam_report(film, seams, warnings, file_to_watch):
    patches = ", ".join(film.color_settings["patches"]) or "whole frame"
    return [
        "## Seams",
        "",
        f"| Second | Parts | Brightness of {patches} | Upper shift (right, down) | Middle shift | Result |",
        "| --- | --- | --- | --- | --- | --- |",
        *(seam_row(seam) for seam in seams),
        "",
        *list_warnings(warnings),
        "",
        "Seams side by side: [Joins.jpg](Joins.jpg), the earlier frame on the left. "
        f"To judge whether they feel natural, watch at normal speed: {file_to_watch.name}.",
    ]
