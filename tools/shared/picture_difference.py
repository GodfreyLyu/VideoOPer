from dataclasses import dataclass

import cv2
import numpy as np

from shared.project_config import CONFIG

BLOCK_SIZE = (16, 16)
LEAST_SHARE_OF_BLOCK = 0.25


@dataclass(frozen=True)
class DifferenceRule:
    is_exact: bool

    @property
    def largest_allowed(self):
        return 0 if self.is_exact else CONFIG["versions"]["encoded_difference"]

    def measure(self, old_picture, new_picture, area):
        difference = pixel_difference(old_picture, new_picture)
        return np.where(area, difference, 0) if self.is_exact else average_in_blocks(difference, area)


def pixel_difference(old_picture, new_picture):
    return cv2.absdiff(old_picture, new_picture).max(2)


def average_in_blocks(difference, area):
    inside = area.astype(np.float64)
    share = cv2.blur(inside, BLOCK_SIZE)
    average = cv2.blur(difference * inside, BLOCK_SIZE) / np.maximum(share, LEAST_SHARE_OF_BLOCK)
    return np.where(area, average, 0)
