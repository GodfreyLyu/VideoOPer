import numpy as np

from color_match.color_space import hue_angle, smooth_step


def fade_in(values, start, end):
    return smooth_step(values, start, end)


def fade_out(values, start, end):
    return 1 - smooth_step(values, start, end)


def relative_rows(height):
    return (np.arange(height, dtype=np.float32) / height)[:, None]


def relative_columns(width):
    return (np.arange(width, dtype=np.float32) / width)[None]


def accent_mask(blue_difference, red_difference, accent):
    saturation = np.hypot(blue_difference, red_difference)
    hue = hue_angle(blue_difference, red_difference)
    rows = relative_rows(len(hue))
    hue_starts, hue_full_from, hue_full_until, hue_ends = accent["hue"]
    top, full_from_row, full_until_row, bottom = accent["y"]
    return (
        fade_in(saturation, 0.045, 0.075)
        * fade_out(hue, hue_full_until, hue_ends)
        * fade_in(hue, hue_starts, hue_full_from)
        * fade_in(rows, top, full_from_row)
        * fade_out(rows, full_until_row, bottom)
    )


def skin_mask(luma, blue_difference, red_difference):
    saturation = np.hypot(blue_difference, red_difference)
    hue = hue_angle(blue_difference, red_difference)
    return fade_in(saturation, 0.035, 0.06) * fade_in(hue, 47, 52) * fade_out(hue, 75, 90) * fade_in(luma, 0.16, 0.26)


def skin_mask_in_box(luma, blue_difference, red_difference, box):
    saturation = np.hypot(blue_difference, red_difference)
    hue = hue_angle(blue_difference, red_difference)
    height, width = luma.shape
    rows, columns = relative_rows(height), relative_columns(width)
    left, right, bottom = box
    return (
        fade_in(saturation, 0.045, 0.07)
        * fade_in(hue, 43, 48)
        * fade_out(hue, 75, 90)
        * fade_in(luma, 0.16, 0.26)
        * fade_in(columns, left - 0.05, left)
        * fade_out(columns, right, right + 0.05)
        * fade_out(rows, bottom, bottom + 0.03)
    )
