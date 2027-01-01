from dataclasses import dataclass

import cv2
import numpy as np

from shared.errors import Stop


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

    @property
    def changed(self):
        return [frame for frame in self.frames if frame.changed_pixels]

    @property
    def frames_without_area(self):
        return [frame.frame for frame in self.frames if not frame.area_pixels]

    @property
    def worst(self):
        return max(self.changed, key=lambda frame: frame.largest_difference, default=None)


@dataclass(frozen=True)
class VersionChanges:
    whole_picture: AreaChanges
    protected: list

    @property
    def damaged(self):
        return [area for area in self.protected if area.changed]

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


def require_same_size(number, old_picture, new_picture):
    if old_picture.shape != new_picture.shape:
        sizes = [f"{picture.shape[1]}x{picture.shape[0]}" for picture in (old_picture, new_picture)]
        raise Stop(f"frame {number} is {sizes[0]} in the old version and {sizes[1]} in the new one")


def require_visible_area(area):
    if len(area.frames_without_area) == len(area.frames):
        raise Stop(f"the mask of {area.name} is empty in every frame, so nothing would be protected")


def find_version_changes(old, new, numbers, areas, rule):
    for area in areas:
        area.require_masks(numbers)
    whole_picture = AreaChanges("whole picture", [])
    protected = [AreaChanges(area.name, []) for area in areas]
    pictures = zip(numbers, old.pictures(numbers), new.pictures(numbers), strict=True)
    for number, old_picture, new_picture in pictures:
        require_same_size(number, old_picture, new_picture)
        shape = old_picture.shape[:2]
        everywhere = np.ones(shape, bool)
        whole_picture.frames.append(measure_frame(number, old_picture, new_picture, everywhere, rule))
        for area, changes in zip(areas, protected, strict=True):
            inside = area.in_frame(number, shape)
            changes.frames.append(measure_frame(number, old_picture, new_picture, inside, rule))
    for changes in protected:
        require_visible_area(changes)
    return VersionChanges(whole_picture, protected)
