from dataclasses import dataclass

import numpy as np

from color_match.color_measuring import average_colors, measure_colors, patch_key
from color_match.color_space import BLUE, GREEN, RED

SAMPLES_PER_HALF = 9
COVERED_PATCH = 0.10
LARGE_CHANGE = 0.25
MOST_HUE_TURN = 12
ACCENT_SATURATION_LIMITS = (0.9, 1.1)
SKIN_LIMITS = (0.96, 1.05)


@dataclass
class ColorSolution:
    target: dict
    grades: dict
    before: dict
    after: dict
    notes: list


def is_missing(values):
    return bool(np.isnan(values).any())


def measure_samples(film, part, settings, grades):
    along_half = np.linspace(0, 1, SAMPLES_PER_HALF)
    progress = np.r_[along_half * 0.5, 0.5 + along_half * 0.5]
    return [measure_colors(picture, settings) for picture in film.sample(part, progress, grades, settings)]


def average_halves(samples):
    return [average_colors(samples[:SAMPLES_PER_HALF]), average_colors(samples[SAMPLES_PER_HALF:])]


def measure_film(film, settings, grades):
    return {part.name: average_halves(measure_samples(film, part, settings, grades)) for part in film.matched_parts()}


def note_covered_patches(part, samples, settings):
    notes = []
    for name in settings["patches"]:
        brightness = np.array([colors[patch_key(name)].mean() for colors in samples])
        variation = (brightness.max() - brightness.min()) / brightness.mean()
        if variation > COVERED_PATCH:
            notes.append(
                f"{part.name}: brightness of the patch {name} varies by {variation:.0%}, something may cover it. "
                "Look at the picture or move the patch"
            )
    return notes


def average_by_length(film, before, item):
    halves = [half for part in film.matched_parts() for half in before[part.name]]
    lengths = np.array([part.length for part in film.matched_parts() for _ in range(2)], float)
    weights = lengths / lengths.sum()
    values = np.array([half[item] for half in halves])
    known = ~np.isnan(values).any(1)
    if not known.any():
        return np.full(values.shape[1], np.nan)
    return (values[known] * weights[known, None]).sum(0) / weights[known].sum()


def choose_target(film, before, reference):
    items = next(iter(before.values()))[0]
    known = {item: colors for item, colors in (reference or {}).items() if not is_missing(colors)}
    return {item: known[item] if item in known else average_by_length(film, before, item) for item in items}


def solve_room_light(target, colors, settings):
    patches = [patch_key(name) for name in settings["patches"]]
    gain = np.exp(sum(np.log(target[patch] / colors[patch]) / len(patches) for patch in patches))
    brightness = float(gain @ [RED, GREEN, BLUE])
    return gain / brightness * (1 + settings["brightness"] * (brightness - 1))


def solve_accent(target, colors):
    turn = float(np.clip(target["accent"][0] - colors["accent"][0], -MOST_HUE_TURN, MOST_HUE_TURN))
    saturation = float(np.clip(target["accent"][1] / colors["accent"][1], *ACCENT_SATURATION_LIMITS))
    return [turn, saturation]


def solve_skin(target, colors, strength):
    return [float(np.clip(1 + strength * (target["skin"][0] / colors["skin"][0] - 1), *SKIN_LIMITS))]


def add_accent_and_skin(grades, target, measured, settings):
    for name, halves in measured.items():
        can_match_accent = not any(is_missing(colors["accent"]) for colors in (target, *halves))
        can_match_skin = not any(is_missing(colors["skin"]) for colors in (target, *halves))
        for grade, colors in zip(grades[name], halves, strict=True):
            if can_match_accent:
                grade["accent"] = solve_accent(target, colors)
            if settings["skin"] and can_match_skin:
                grade["skin"] = solve_skin(target, colors, settings["skin"])


def note_large_changes(grades):
    return [
        f"{name} needs a change of more than {LARGE_CHANGE:.0%}. It may be another scene, or a patch is in the wrong "
        "place. Look at the picture first"
        for name, halves in grades.items()
        for grade in halves
        if abs(np.array(grade["room"]) - 1).max() > LARGE_CHANGE
    ]


def note_missing_accent(grades, settings):
    if not settings["accent"]:
        return []
    return [
        f"{name}: the color of {settings['accent']['name']} was not found, "
        "so only white balance and brightness were changed"
        for name, halves in grades.items()
        if "accent" not in halves[0]
    ]


def solve_grades(film, settings, reference):
    samples = {part.name: measure_samples(film, part, settings, None) for part in film.matched_parts()}
    before = {name: average_halves(part_samples) for name, part_samples in samples.items()}
    notes = [note for part in film.matched_parts() for note in note_covered_patches(part, samples[part.name], settings)]
    target = choose_target(film, before, reference)
    grades = {
        name: [{"room": solve_room_light(target, colors, settings).tolist()} for colors in halves]
        for name, halves in before.items()
    }
    notes += note_large_changes(grades)
    add_accent_and_skin(grades, target, measure_film(film, settings, grades), settings)
    notes += note_missing_accent(grades, settings)
    return ColorSolution(target, grades, before, measure_film(film, settings, grades), notes)
