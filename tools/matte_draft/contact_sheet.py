import cv2
import numpy as np
from PIL import Image

from matte_draft.mask_folder import mask_path
from shared.numbered_pictures import read_picture
from shared.sheet_drawing import QUIET, WARNING, draw_text, new_sheet

MOST_FRAMES = 5
LONGEST_SIDE = 560
CAPTION_HEIGHT = 40
GAP = 6
CUT_AWAY_COLOR = (255, 0, 200)
COLOR_STRENGTH = 0.75


def evenly_spaced(numbers):
    positions = np.linspace(0, len(numbers) - 1, MOST_FRAMES).round()
    return sorted({numbers[int(position)] for position in positions})


def lay_matte_over(picture, mask):
    cut_away = COLOR_STRENGTH * (1 - mask[..., None] / 255)
    return (picture * (1 - cut_away) + np.array(CUT_AWAY_COLOR) * cut_away).astype(np.uint8)


def size_on_sheet(size):
    return tuple(round(side * LONGEST_SIDE / max(size)) for side in size)


def draw_caption(draw, left, number, is_empty):
    text = f"Frame {number}: nothing found" if is_empty else f"Frame {number}"
    draw_text(draw, (left + 4, 8), text, 20, WARNING if is_empty else QUIET)


def write_contact_sheet(path, source, numbers, size, masks_folder, empty_frames):
    frames = evenly_spaced(numbers)
    width, height = size_on_sheet(size)
    sheet, draw = new_sheet(len(frames) * (width + GAP), CAPTION_HEIGHT + 2 * (height + GAP))
    for column, number in enumerate(frames):
        left = column * (width + GAP)
        picture = next(source.pictures([number]))
        mask = read_picture(mask_path(masks_folder, number), cv2.IMREAD_GRAYSCALE)
        draw_caption(draw, left, number, number in empty_frames)
        for row, shown in enumerate((picture, lay_matte_over(picture, mask))):
            small = Image.fromarray(shown).resize((width, height), Image.LANCZOS)
            sheet.paste(small, (left, CAPTION_HEIGHT + row * (height + GAP)))
    sheet.save(path, quality=90)
