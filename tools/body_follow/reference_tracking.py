from concurrent.futures import ThreadPoolExecutor

import numpy as np

from body_follow.part_tracking import PartTracker

MOST_REFERENCES = 5


def choose_references(in_source, in_film):
    found = np.flatnonzero(np.isfinite(in_source + in_film).all(axis=(1, 2)))
    middles = (np.arange(MOST_REFERENCES) + 0.5) / MOST_REFERENCES
    return np.unique(found[(middles * len(found)).astype(int)]) if len(found) else found


def motion_between(earlier, later):
    turn = later[:, :2] @ np.linalg.inv(earlier[:, :2])
    return np.column_stack([turn, later[:, 2] - turn @ earlier[:, 2]])


def shift_of(motions, center):
    return motions[..., :2] @ np.array(center) + motions[..., 2] - center


def carried_box(box, motion):
    return box.moved(*shift_of(motion, box.center))


class ReferenceTracker:
    def __init__(self, placed, box, motions, reference, picture):
        self.placed = placed
        self.motions = motions
        self.start = motions[reference]
        self.tracker = PartTracker(picture, placed.box_to_measure(carried_box(box, self.start)))

    def find(self, picture, position):
        expected = motion_between(self.start, self.motions[position])
        motion = self.tracker.find_near(picture, self.placed.motion_to_measure(expected))
        return self.placed.motion_in_film(motion)


def start_trackers(placed, boxes, numbers, motions, references):
    pictures = {position: next(placed.forwards([numbers[position]])) for position in {*np.concatenate(references)}}
    return [
        ReferenceTracker(placed, box, followed, position, pictures[position])
        for box, followed, chosen in zip(boxes, motions, references, strict=True)
        for position in chosen
    ]


def find_all(pool, trackers, picture, position):
    return list(pool.map(lambda tracker: tracker.find(picture, position), trackers))


def track_from_references(placed, boxes, numbers, motions, references):
    trackers = start_trackers(placed, boxes, numbers, motions, references)
    with ThreadPoolExecutor() as pool:
        pictures = enumerate(placed.forwards(numbers))
        found = [find_all(pool, trackers, picture, position) for position, picture in pictures]
    by_tracker = np.array(found).reshape(len(numbers), len(trackers), 2, 3).swapaxes(0, 1)
    return np.split(by_tracker, np.cumsum([len(chosen) for chosen in references])[:-1])
