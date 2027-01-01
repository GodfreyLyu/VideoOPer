from dataclasses import dataclass

import cv2
import numpy as np

from outline_check.outline_motion import may_be_motion
from shared.project_config import CONFIG

PERSON_FROM = 128
MISSING, EXTRA, EMPTY, FULL = "missing", "extra", "mask is empty", "mask is full"
THIN_REACH = 1


@dataclass(frozen=True)
class OddPlace:
    frame: int
    kind: str
    box: tuple
    area: int
    strength: float
    shape: np.ndarray
    may_be_motion: bool

    @property
    def visibility(self):
        return self.area * self.strength


def is_empty(mask):
    return mask.max() < PERSON_FROM


def is_full(mask):
    return mask.min() >= PERSON_FROM


def missing_depth(masks):
    two_before, before, now, after, two_after = masks
    only_now = cv2.subtract(cv2.min(before, after), now)
    now_and_after = cv2.subtract(cv2.min(before, two_after), cv2.max(now, after))
    before_and_now = cv2.subtract(cv2.min(two_before, after), cv2.max(before, now))
    return cv2.max(only_now, cv2.max(now_and_after, before_and_now))


def extra_depth(masks):
    return missing_depth([cv2.bitwise_not(mask) for mask in masks])


def without_thin_lines(area, scale):
    return cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones(scale.brush_size(THIN_REACH), np.uint8))


def separate_shapes(area):
    _, labels, sizes, _ = cv2.connectedComponentsWithStats(area, connectivity=8)
    for label, (left, top, width, height, _) in enumerate(sizes[1:].tolist(), start=1):
        yield (left, top, width, height), labels[top : top + height, left : left + width] == label


def find_shapes(depth, scale):
    changed = (depth > CONFIG["outline"]["change"]).astype(np.uint8)
    for box, shape in separate_shapes(without_thin_lines(changed, scale)):
        if shape.sum() >= scale.area(CONFIG["outline"]["area_px"]):
            yield box, shape


def find_whole_shape(depth):
    changed = (depth > CONFIG["outline"]["change"]).astype(np.uint8)
    left, top, width, height = cv2.boundingRect(changed)
    if width:
        yield (left, top, width, height), changed[top : top + height, left : left + width] > 0


def measure_place(frame, kind, depth, box, shape, may_be_motion):
    left, top, width, height = box
    strength = depth[top : top + height, left : left + width][shape].mean() / 255
    return OddPlace(frame, kind, box, int(shape.sum()), round(float(strength), 2), shape, may_be_motion)


def find_odd_places(frame, masks, scale):
    now = masks[len(masks) // 2]
    missing, extra = missing_depth(masks), extra_depth(masks)
    for kind, is_lost, depth in ((EMPTY, is_empty(now), missing), (FULL, is_full(now), extra)):
        if is_lost:
            return [measure_place(frame, kind, depth, *found, False) for found in find_whole_shape(depth)]
    return [
        measure_place(frame, kind, depth, box, shape, may_be_motion(masks, box, shape, scale))
        for kind, depth in ((MISSING, missing), (EXTRA, extra))
        for box, shape in find_shapes(depth, scale)
    ]
