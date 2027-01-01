import cv2
import numpy as np

from shared.errors import Stop
from shared.numbered_pictures import read_picture

LARGEST_COLOR = 8
OPAQUE = 255


def to_eight_bits(picture, path):
    if picture.dtype == np.uint8:
        return picture
    if picture.dtype == np.uint16:
        return cv2.convertScaleAbs(picture, alpha=1 / 257)
    raise Stop(f"{path} is not an 8 or 16 bit picture")


def has_colors(blue, green, red):
    return max(cv2.absdiff(blue, green).max(), cv2.absdiff(green, red).max()) > LARGEST_COLOR


def read_mask(path):
    mask = to_eight_bits(read_picture(path, cv2.IMREAD_UNCHANGED), path)
    if mask.ndim == 2:
        return mask
    channels = cv2.split(mask)
    if has_colors(*channels[:3]):
        raise Stop(f"{path} is a color picture, not a mask. Give gray masks, white is the person")
    if len(channels) == 4 and channels[3].min() < OPAQUE:
        raise Stop(f"{path} is transparent in places, so it is no mask. Save its transparency as gray masks first")
    return channels[0]
