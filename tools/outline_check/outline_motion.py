import cv2
import numpy as np

from shared.project_config import CONFIG

SURROUNDINGS = 6


def crop_around(mask, box, margin):
    left, top, width, height = box
    rows = np.arange(top - margin, top + height + margin).clip(0, mask.shape[0] - 1)
    columns = np.arange(left - margin, left + width + margin).clip(0, mask.shape[1] - 1)
    return mask[np.ix_(rows, columns)]


def grow(shape, margin):
    outside = np.pad(~shape, margin, constant_values=True).astype(np.uint8)
    return cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= margin


def may_be_motion(masks, box, shape, scale):
    _, before, _, after, _ = masks
    margin = max(scale.length(SURROUNDINGS), round(shape.sum() ** 0.5 / 2))
    difference = cv2.absdiff(crop_around(before, box, margin), crop_around(after, box, margin))
    change = difference[grow(shape, margin)].sum() / 255 / shape.sum()
    return bool(change > CONFIG["outline"]["motion"])
