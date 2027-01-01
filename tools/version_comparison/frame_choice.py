import numpy as np

MOST_FRAMES = 5


def worst_first(changes):
    return sorted(changes, key=lambda change: -change.largest_difference)


def evenly_spaced(numbers):
    return [numbers[int(position)] for position in np.linspace(0, len(numbers) - 1, MOST_FRAMES).round()]


def is_apart(number, chosen, distance):
    return all(abs(number - other) >= distance for other in chosen)


def choose_frames(changes, numbers):
    chosen = {area.worst.frame for area in worst_areas_first(changes.damaged)[:MOST_FRAMES]}
    distance = max(1, len(numbers) // (2 * MOST_FRAMES))
    others = [change.frame for change in worst_first(changes.whole_picture.changed)]
    for number in [*others, *evenly_spaced(numbers)]:
        if len(chosen) < MOST_FRAMES and is_apart(number, chosen, distance):
            chosen.add(number)
    return sorted(chosen)


def worst_areas_first(areas):
    return sorted(areas, key=lambda area: -area.worst.largest_difference)


def change_to_enlarge(changes, number):
    for area in [*worst_areas_first(changes.damaged), changes.whole_picture]:
        for change in area.changed:
            if change.frame == number:
                return change
    return None
