import numpy as np

from clip_check.clip_frames import WRISTS, visible
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH

FEWEST_WRIST_POINTS = 8
MARGIN_LEFT_TOP = (90, 90)
MARGIN_RIGHT_BOTTOM = (110, 110)


def parse_hand_area(text):
    return tuple(int(value) for value in text.split(","))


def find_hand_area(clip):
    wrists = visible(clip.joints[:, WRISTS].reshape(-1, 2))
    if len(wrists) < FEWEST_WRIST_POINTS:
        return 0, int(CANVAS_HEIGHT * 0.4), CANVAS_WIDTH, int(CANVAS_HEIGHT * 0.75)
    left, top = np.percentile(wrists, 3, 0) - MARGIN_LEFT_TOP
    right, bottom = np.percentile(wrists, 97, 0) + MARGIN_RIGHT_BOTTOM
    return int(max(0, left)), int(max(0, top)), int(min(CANVAS_WIDTH, right)), int(min(CANVAS_HEIGHT, bottom))


def pixels_in_area(gray_frames, area):
    left, top, right, bottom = [value // 4 for value in area]
    return gray_frames[:, top:bottom, left:right].reshape(len(gray_frames), -1)
