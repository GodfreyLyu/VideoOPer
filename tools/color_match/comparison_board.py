import numpy as np
from PIL import Image

from shared.sheet_drawing import PALE, SOURCE_ACCENT, draw_fitted_text, draw_text, new_sheet

PICTURE_WIDTH, PICTURE_HEIGHT = 200, 356
GAP = 4
CAPTION_HEIGHT = 30
FEWEST_COLUMNS = 4


class ComparisonBoard:
    def __init__(self, columns):
        width = max(FEWEST_COLUMNS, columns) * (PICTURE_WIDTH + GAP) + GAP
        self.sheet, self.draw = new_sheet(width, 2 * (PICTURE_HEIGHT + CAPTION_HEIGHT) + 8)

    def paste(self, picture, column, row):
        small = Image.fromarray(picture).resize((PICTURE_WIDTH, PICTURE_HEIGHT), Image.LANCZOS)
        top = row * (PICTURE_HEIGHT + CAPTION_HEIGHT) + CAPTION_HEIGHT
        self.sheet.paste(small, (GAP + column * (PICTURE_WIDTH + GAP), top))

    def add_reference(self, picture):
        draw_text(self.draw, (8, 7), "Reference", 17, SOURCE_ACCENT)
        self.paste(picture, 0, 0)
        self.paste(picture, 0, 1)

    def add_clip(self, column, name, before, after):
        left = 8 + column * (PICTURE_WIDTH + GAP)
        for row, (caption, picture) in enumerate(((f"{name} before", before), (f"{name} after", after))):
            top = 7 + row * (PICTURE_HEIGHT + CAPTION_HEIGHT)
            draw_fitted_text(self.draw, (left, top), caption, PICTURE_WIDTH - 6, 17, PALE)
            self.paste(picture, column, row)


def middle_picture(film, part, grades, settings):
    picture = film.sample(part, [0.5], grades, settings, full_size=True)[0]
    return np.round(picture * 255).astype(np.uint8)


def write_comparison_board(file, film, grades, settings, reference_picture):
    parts = film.matched_parts()
    first_column = 0 if reference_picture is None else 1
    board = ComparisonBoard(first_column + len(parts))
    if reference_picture is not None:
        board.add_reference(reference_picture)
    for column, part in enumerate(parts, first_column):
        before, after = [middle_picture(film, part, applied, settings) for applied in (None, grades)]
        board.add_clip(column, part.name, before, after)
    board.sheet.save(file, quality=92)
