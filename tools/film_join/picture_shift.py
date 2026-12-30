import cv2
import numpy as np

STEPS_PER_SIZE = 8
STEADYING = 4e-6


def blur(picture, sigma):
    return cv2.GaussianBlur(picture, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def resize(picture, width, height):
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_LINEAR)


def shift_picture(picture, shift, interpolation=cv2.INTER_LINEAR):
    rows, columns = np.mgrid[: picture.shape[0], : picture.shape[1]].astype(np.float32)
    return cv2.remap(picture, columns + shift[0], rows + shift[1], interpolation, borderMode=cv2.BORDER_REPLICATE)


def improve_shift(shift, first, second, sigma):
    def around(values):
        return blur(values.astype(np.float32), sigma)

    shifted = shift_picture(second, shift)
    slope_y, slope_x = np.gradient((shifted + first) / 2)
    difference = shifted - first
    xx = around(slope_x * slope_x) + STEADYING
    xy = around(slope_x * slope_y)
    yy = around(slope_y * slope_y) + STEADYING
    xt, yt = around(slope_x * difference), around(slope_y * difference)
    determinant = xx * yy - xy * xy
    step = np.stack([-(yy * xt - xy * yt) / determinant, -(xx * yt - xy * xt) / determinant])
    return shift + step.clip(-2, 2).astype(np.float32)


def measure_shift(first, second):
    height, width = first.shape
    shift = np.zeros((2, height, width), np.float32)
    for reduction in (4, 2, 1):
        small_width, small_height = width // reduction, height // reduction
        small_first, small_second = [
            resize(blur(picture, reduction * 0.6), small_width, small_height) for picture in (first, second)
        ]
        small_shift = np.stack([resize(axis, small_width, small_height) for axis in shift]) / reduction
        for _ in range(STEPS_PER_SIZE):
            small_shift = improve_shift(small_shift, small_first, small_second, 12 / reduction + 1)
        shift = np.stack([resize(axis, width, height) for axis in small_shift]) * reduction
    return shift
