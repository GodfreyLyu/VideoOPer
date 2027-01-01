from dataclasses import dataclass, field

import cv2
import numpy as np

from shared.errors import Stop
from version_comparison.old_on_new import OldOnNew, covered_by_old, lay_old_on_new


@dataclass(frozen=True)
class FrameChange:
    frame: int
    area_pixels: int
    changed_pixels: int
    largest_difference: float
    worst_place: tuple
    box: tuple


@dataclass(frozen=True)
class AreaChanges:
    name: str
    frames: list
    uncovered: dict = field(default_factory=dict)

    @property
    def changed(self):
        return [frame for frame in self.frames if frame.changed_pixels]

    @property
    def frames_without_area(self):
        return [frame.frame for frame in self.frames if not frame.area_pixels and frame.frame not in self.uncovered]

    @property
    def worst(self):
        return max(self.changed, key=lambda frame: frame.largest_difference, default=None)

    @property
    def least_covered(self):
        counts = [
            (self.uncovered[frame.frame], self.uncovered[frame.frame] + frame.area_pixels)
            for frame in self.frames
            if frame.frame in self.uncovered
        ]
        return max(counts, key=lambda count: count[0] / count[1])


@dataclass(frozen=True)
class VersionChanges:
    whole_picture: AreaChanges
    protected: list
    old_on_new: OldOnNew = None

    @property
    def damaged(self):
        return [area for area in self.protected if area.changed]

    @property
    def partly_covered(self):
        return [area for area in self.protected if area.uncovered]

    @property
    def damaged_frames(self):
        return {change.frame for area in self.damaged for change in area.changed}


def measure_frame(number, old_picture, new_picture, area, rule):
    difference = rule.measure(old_picture, new_picture, area)
    changed = difference > rule.largest_allowed
    row, column = np.unravel_index(difference.argmax(), difference.shape)
    return FrameChange(
        frame=number,
        area_pixels=int(area.sum()),
        changed_pixels=int(changed.sum()),
        largest_difference=round(float(difference.max()), 2),
        worst_place=(int(column), int(row)),
        box=tuple(cv2.boundingRect(changed.astype(np.uint8))),
    )


def measure_protected(number, old_picture, new_picture, inside, covered, rule, changes):
    changes.frames.append(measure_frame(number, old_picture, new_picture, inside & covered, rule))
    uncovered = int((inside & ~covered).sum())
    if uncovered:
        changes.uncovered[number] = uncovered


def require_compared_area(area):
    if any(frame.area_pixels for frame in area.frames):
        return
    if area.uncovered:
        raise Stop(
            f"the old picture does not reach {area.name} in any frame, so nothing of it would be compared. "
            "Check --old-at or leave this area out"
        )
    raise Stop(f"the mask of {area.name} is empty in every frame, so nothing would be protected")


def find_version_changes(old, new, numbers, areas, rule, old_on_new=None):
    for area in areas:
        area.require_masks(numbers)
    whole_picture = AreaChanges("whole picture", [])
    protected = [AreaChanges(area.name, []) for area in areas]
    pictures = zip(numbers, old.pictures(numbers), new.pictures(numbers), strict=True)
    for number, old_picture, new_picture in pictures:
        old_picture = lay_old_on_new(old_on_new, number, old_picture, new_picture)
        shape = new_picture.shape[:2]
        covered = covered_by_old(old_on_new, shape)
        whole_picture.frames.append(measure_frame(number, old_picture, new_picture, covered, rule))
        for area, changes in zip(areas, protected, strict=True):
            inside = area.in_frame(number, shape)
            measure_protected(number, old_picture, new_picture, inside, covered, rule, changes)
    for changes in protected:
        require_compared_area(changes)
    return VersionChanges(whole_picture, protected, old_on_new)
