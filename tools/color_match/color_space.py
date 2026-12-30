import numpy as np

RED, GREEN, BLUE = 0.2126, 0.7152, 0.0722
HIGHLIGHTS_FROM = 0.88


def split_luma_chroma(rgb):
    luma = RED * rgb[..., 0] + GREEN * rgb[..., 1] + BLUE * rgb[..., 2]
    return luma, (rgb[..., 2] - luma) / 1.8556, (rgb[..., 0] - luma) / 1.5748


def join_luma_chroma(luma, blue_difference, red_difference):
    red = luma + 1.5748 * red_difference
    blue = luma + 1.8556 * blue_difference
    return np.stack([red, (luma - RED * red - BLUE * blue) / GREEN, blue], -1)


def smooth_step(values, start, end):
    share = np.clip((values - start) / (end - start), 0, 1)
    return share * share * (3 - 2 * share)


def hue_angle(blue_difference, red_difference):
    return np.degrees(np.arctan2(red_difference, -blue_difference))


def turn_hue(blue_difference, red_difference, degrees, saturation):
    angle = np.radians(degrees)
    x, y = -blue_difference, red_difference
    turned_x = x * np.cos(angle) - y * np.sin(angle)
    turned_y = x * np.sin(angle) + y * np.cos(angle)
    return -turned_x * saturation, turned_y * saturation


def protect_highlights(rgb):
    room = 1 - HIGHLIGHTS_FROM
    softened = HIGHLIGHTS_FROM + room * (1 - np.exp(-(rgb - HIGHLIGHTS_FROM) / room))
    return np.where(rgb > HIGHLIGHTS_FROM, softened, rgb)
