from itertools import pairwise

from shared.errors import Stop
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from shared.project_config import CONFIG

SMALLEST_PATCH = 16
ACCENT_ITEMS = {"name", "hue", "y"}
OPTIONAL_ACCENT_ITEMS = {"measure_from"}


def check_patch(name, box):
    is_inside = len(box) == 4 and 0 <= box[0] < box[2] <= CANVAS_WIDTH and 0 <= box[1] < box[3] <= CANVAS_HEIGHT
    if not is_inside:
        raise Stop(f"patch {name} must be [left, top, right, bottom] within {CANVAS_WIDTH}x{CANVAS_HEIGHT}, not {box}")
    if min(box[2] - box[0], box[3] - box[1]) < SMALLEST_PATCH:
        raise Stop(f"patch {name} is too small, each side needs at least {SMALLEST_PATCH}")


def is_rising(numbers):
    return all(low < high for low, high in pairwise(numbers))


def check_accent(accent):
    if not ACCENT_ITEMS <= set(accent) <= ACCENT_ITEMS | OPTIONAL_ACCENT_ITEMS:
        raise Stop("accent needs name, hue and y, with measure_from as an option")
    for item in ("hue", "y"):
        if len(accent[item]) != 4 or not is_rising(accent[item]):
            raise Stop(f"{item} of accent must be 4 rising numbers: starts, fully in, fully in until, ends")


def read_color_settings(film_settings=None):
    changes = {item: value for item, value in (film_settings or {}).items() if item != "reference"}
    unknown = set(changes) - set(CONFIG["color_match"])
    if unknown:
        raise Stop("unknown item in color_match: " + ", ".join(sorted(unknown)))
    settings = {**CONFIG["color_match"], **changes}
    for name, box in settings["patches"].items():
        check_patch(name, box)
    if settings["accent"]:
        check_accent(settings["accent"])
    return settings
