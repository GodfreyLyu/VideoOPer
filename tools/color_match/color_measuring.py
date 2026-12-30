import cv2
import numpy as np

from color_match.color_masks import accent_mask, skin_mask
from color_match.color_space import hue_angle, split_luma_chroma
from shared.errors import Stop
from shared.measuring_canvas import QUARTER_CANVAS_SIZE, read_canvas_picture
from shared.missing_values import missing_values_allowed
from shared.project_config import PROJECT_FOLDER

SMALL_HEIGHT = QUARTER_CANVAS_SIZE[1]
FEWEST_PIXELS = 60
SURELY_INSIDE = 0.8
IMAGE_TYPES = (".png", ".jpg", ".jpeg")
SECONDS_AROUND_REFERENCE = (-0.6, -0.3, 0, 0.3, 0.6)


def shrink(picture):
    return cv2.resize(picture, QUARTER_CANVAS_SIZE, interpolation=cv2.INTER_AREA)


def patch_key(name):
    return "patch:" + name


def measure_patch(picture, box):
    left, top, right, bottom = [value // 4 for value in box]
    return np.median(picture[top:bottom, left:right].reshape(-1, 3), 0)


def measure_accent(luma, blue, red, accent):
    if not accent:
        return [np.nan] * 3
    inside = accent_mask(blue, red, accent) > SURELY_INSIDE
    inside[: int(SMALL_HEIGHT * accent.get("measure_from", 0))] = False
    if inside.sum() <= FEWEST_PIXELS:
        return [np.nan] * 3
    saturation = np.hypot(blue, red)[inside] / luma[inside]
    return [np.median(hue_angle(blue, red)[inside]), np.median(saturation), np.median(luma[inside])]


def measure_skin(luma, blue, red):
    inside = skin_mask(luma, blue, red) > SURELY_INSIDE
    return [luma[inside].mean() if inside.sum() > FEWEST_PIXELS else np.nan]


def measure_colors(small_picture, settings):
    luma, blue, red = split_luma_chroma(small_picture)
    patches = {patch_key(name): measure_patch(small_picture, box) for name, box in settings["patches"].items()}
    return patches | {
        "accent": measure_accent(luma, blue, red, settings["accent"]),
        "skin": measure_skin(luma, blue, red),
    }


def average_colors(measurements):
    with missing_values_allowed():
        return {item: np.nanmean([colors[item] for colors in measurements], 0) for item in measurements[0]}


def split_reference(reference):
    path, at, seconds = str(reference).rpartition("@")
    return (path, float(seconds or 0)) if at else (str(reference), 0.0)


def read_reference_pictures(path, seconds):
    if path.suffix.lower() in IMAGE_TYPES:
        pictures = [read_canvas_picture(path)]
    else:
        pictures = [read_canvas_picture(path, max(0, seconds + offset)) for offset in SECONDS_AROUND_REFERENCE]
    return [picture for picture in pictures if picture is not None]


def measure_reference(reference, settings):
    name, seconds = split_reference(reference)
    path = PROJECT_FOLDER / name
    if not path.is_file():
        raise Stop(f"cannot find the reference {name}")
    pictures = read_reference_pictures(path, seconds)
    if not pictures:
        raise Stop(f"no picture could be read from the reference {reference}")
    small = [shrink(picture).astype(np.float32) / 255 for picture in pictures]
    return average_colors([measure_colors(picture, settings) for picture in small]), pictures[len(pictures) // 2]
