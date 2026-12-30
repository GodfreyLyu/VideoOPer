from PIL import Image

from film_join.film_size import FILM_PIXELS_PER_REPORT_PIXEL
from shared.sheet_drawing import QUIET, WARNING, draw_fitted_text, new_sheet

COLUMNS = 5
PICTURE_WIDTH, PICTURE_HEIGHT, HANDS_HEIGHT = 188, 334, 129
PICTURE_GAP = 3
CAPTION_HEIGHT = 52
CELL_WIDTH = 2 * PICTURE_WIDTH + 14
CELL_HEIGHT = PICTURE_HEIGHT + 130 + 58
MARGIN = 6
HANDS = (150, 560, 690, 930)
TITLE_COLOR = (200, 206, 204)


def describe_seam(seam):
    return ", ".join(seam["notes"]) or ("no jump found" if seam["same"] else "change of scene")


def draw_captions(draw, left, top, seam):
    title = f"{seam['at_s']:.2f}s  {seam['a'][:12]} to {seam['b'][:12]}"
    color = WARNING if seam["notes"] else TITLE_COLOR
    draw_fitted_text(draw, (left + 2, top + 6), title, 2 * PICTURE_WIDTH, 17, color)
    draw_fitted_text(draw, (left + 2, top + 27), describe_seam(seam), 2 * PICTURE_WIDTH, 17, QUIET)


def paste_frame(sheet, left, top, picture):
    picture = Image.fromarray(picture)
    hands = picture.crop([round(value * FILM_PIXELS_PER_REPORT_PIXEL) for value in HANDS])
    sheet.paste(picture.resize((PICTURE_WIDTH, PICTURE_HEIGHT), Image.LANCZOS), (left, top))
    hands_top = top + PICTURE_HEIGHT + PICTURE_GAP
    sheet.paste(hands.resize((PICTURE_WIDTH, HANDS_HEIGHT), Image.LANCZOS), (left, hands_top))


def write_seam_sheet(file, frame_rate, seams, pictures):
    rows = (len(seams) + COLUMNS - 1) // COLUMNS
    sheet, draw = new_sheet(min(COLUMNS, len(seams)) * CELL_WIDTH + MARGIN, rows * CELL_HEIGHT)
    for slot, seam in enumerate(seams):
        left, top = MARGIN + slot % COLUMNS * CELL_WIDTH, slot // COLUMNS * CELL_HEIGHT
        draw_captions(draw, left, top, seam)
        frame = round(seam["at_s"] * frame_rate)
        paste_frame(sheet, left, top + CAPTION_HEIGHT, pictures[frame - 1])
        paste_frame(sheet, left + PICTURE_WIDTH + PICTURE_GAP, top + CAPTION_HEIGHT, pictures[frame])
    sheet.save(file, quality=91)
