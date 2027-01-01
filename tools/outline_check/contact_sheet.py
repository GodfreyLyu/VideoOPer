import cv2
from PIL import Image, ImageOps

from shared.frame_numbers import describe_numbers
from shared.sheet_drawing import BACKGROUND, PALE, QUIET, WARNING, draw_fitted_text, draw_text, new_sheet

MOST_FAULTS = 8
MOST_POSSIBLE_MOTIONS = 2
TEXT_WIDTH = 220
TILE = 230
GAP = 6
HEADER_HEIGHT = 36
MOMENTS = ("before", "wrong", "after")
MARK_COLOR = (255, 70, 60)
SURROUNDINGS = 2.2
SMALLEST_VIEW = 1 / 9


def view_around(box, shape):
    left, top, width, height = box
    reach = round(max(width * SURROUNDINGS, height * SURROUNDINGS, shape[1] * SMALLEST_VIEW) / 2)
    column, row = left + width // 2, top + height // 2
    return slice(max(0, row - reach), row + reach), slice(max(0, column - reach), column + reach)


def enlarge_place(picture, box):
    view = view_around(box, picture.shape)
    line = max(1, (view[0].stop - view[0].start) // 110)
    left, top, width, height = box
    corner, opposite = (left - 2 * line, top - 2 * line), (left + width + 2 * line, top + height + 2 * line)
    marked = cv2.rectangle(picture.copy(), corner, opposite, MARK_COLOR, line)
    return ImageOps.pad(Image.fromarray(marked[view]), (TILE, TILE), Image.LANCZOS, BACKGROUND)


def pictures_of_mask(masks, frames):
    return [cv2.cvtColor(masks.read(frame), cv2.COLOR_GRAY2RGB) for frame in frames]


def choose_moments(flash):
    first = flash.frames[0] - 1
    return 0, flash.worst.frame - first, len(flash.frames) + 1


def pictures_to_show(flash, masks, film):
    frames = range(flash.frames[0] - 1, flash.frames[-1] + 2)
    sources = [list(film.frames(frames))] if film else []
    sources.append(pictures_of_mask(masks, frames))
    return [enlarge_place(source[moment], flash.worst.box) for source in sources for moment in choose_moments(flash)]


def draw_header(draw, names):
    titles = [f"{name}, {moment}" for name in names for moment in MOMENTS]
    for column, title in enumerate(titles):
        draw_text(draw, (TEXT_WIDTH + column * (TILE + GAP) + 4, 8), title, 16, QUIET)


def draw_description(draw, top, flash):
    worst = flash.worst
    title = f"Frame {describe_numbers(flash.frames)}"
    draw_text(draw, (12, top + 8), title, 20, PALE if flash.may_be_motion else WARNING)
    details = (worst.kind, f"{worst.area} px at {worst.box[:2]}", "may be motion" if flash.may_be_motion else "")
    for line, text in enumerate(details):
        draw_fitted_text(draw, (12, top + 40 + line * 24), text, TEXT_WIDTH - 20, 16, QUIET)


def write_contact_sheet(path, check, masks, film):
    flashes = [*check.faults[:MOST_FAULTS], *check.possible_motions[:MOST_POSSIBLE_MOTIONS]]
    if not flashes:
        return False
    names = ("Film", "Mask") if film else ("Mask",)
    width = TEXT_WIDTH + len(names) * len(MOMENTS) * (TILE + GAP)
    sheet, draw = new_sheet(width, HEADER_HEIGHT + len(flashes) * (TILE + GAP))
    draw_header(draw, names)
    for row, flash in enumerate(flashes):
        top = HEADER_HEIGHT + row * (TILE + GAP)
        draw_description(draw, top, flash)
        for column, tile in enumerate(pictures_to_show(flash, masks, film)):
            sheet.paste(tile, (TEXT_WIDTH + column * (TILE + GAP), top))
    sheet.save(path, quality=90)
    return True
