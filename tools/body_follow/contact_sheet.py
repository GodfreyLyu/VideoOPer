import numpy as np
from PIL import Image, ImageDraw

from body_follow.frame_choice import choose_sheet_frames, worst_gap
from body_follow.part_tracking import carry, is_found
from shared.sheet_drawing import PALE, QUIET, WARNING, draw_fitted_text, draw_outlined_text, draw_text, new_sheet

PICTURE_WIDTH = 360
CAPTION_HEIGHT = 44
LEGEND_HEIGHT = 40
GAP = 6
REFERENCE_COLOR = (200, 200, 200)
SOURCE_COLOR = (70, 220, 130)
FILM_COLOR = (255, 70, 60)
LEGEND = (
    (REFERENCE_COLOR, "gray: place in the reference frame"),
    (SOURCE_COLOR, "green: usual place against the source body"),
    (FILM_COLOR, "red: where the film shows it"),
)


class FilmView:
    def __init__(self, film_area):
        self.scale = PICTURE_WIDTH / film_area.right
        self.size = (PICTURE_WIDTH, round(film_area.bottom * self.scale))

    def show(self, picture, area):
        view = Image.new("RGB", self.size)
        left, top, right, bottom = [round(edge * self.scale) for edge in area]
        view.paste(Image.fromarray(picture).resize((right - left, bottom - top), Image.LANCZOS), (left, top))
        return view

    def outline(self, view, corners, color):
        points = [tuple(float(edge) * self.scale for edge in corner) for corner in corners]
        ImageDraw.Draw(view).polygon(points, outline=color, width=2)

    def outline_moved(self, view, box, motion, color):
        if is_found(motion):
            self.outline(view, carry(motion, np.array(box.corners)), color)

    def name(self, view, part):
        left, top = part.film_box.left * self.scale, part.film_box.top * self.scale
        draw_outlined_text(ImageDraw.Draw(view), (left + 4, top + 2), part.name, 14)


def show_source(film_view, picture, area, motions, position):
    view = film_view.show(picture, area)
    for motion in motions:
        film_view.outline(view, motion.part.source_box.corners, REFERENCE_COLOR)
        film_view.outline_moved(view, motion.part.source_box, motion.source[position], SOURCE_COLOR)
    return view


def show_film(film_view, picture, area, motions, position):
    view = film_view.show(picture, area)
    for motion in motions:
        film_view.outline(view, motion.part.film_box.corners, REFERENCE_COLOR)
        film_view.outline_moved(view, motion.part.film_box, motion.expected[position], SOURCE_COLOR)
        film_view.outline_moved(view, motion.part.film_box, motion.film[position], FILM_COLOR)
        film_view.name(view, motion.part)
    return view


def draw_legend(draw):
    left = 12
    for color, text in LEGEND:
        draw_text(draw, (left, 10), text, 16, color)
        left += PICTURE_WIDTH


def describe_frame(follow, position):
    gap = worst_gap(follow, position)
    lost = [part.name for part in follow.parts if not part.is_measured[position]]
    texts = [f"{gap.name}: {gap.distances[position]:.1f} px"] if gap.is_measured[position] else []
    texts += [f"not measured: {', '.join(lost)}"] if lost else []
    return ", ".join(texts), WARNING if lost or gap.is_over_limit[position] else PALE


def draw_caption(draw, left, follow, position):
    text, color = describe_frame(follow, position)
    draw_text(draw, (left + 4, LEGEND_HEIGHT + 2), f"Frame {follow.numbers[position]}, source and film", 16, QUIET)
    draw_fitted_text(draw, (left + 4, LEGEND_HEIGHT + 22), text, 2 * PICTURE_WIDTH - 8, 16, color)


def write_contact_sheet(path, source, film, follow, findings):
    positions = choose_sheet_frames(follow, findings)
    film_view = FilmView(film.area)
    frame_width = 2 * PICTURE_WIDTH + GAP
    top = LEGEND_HEIGHT + CAPTION_HEIGHT
    width = max(len(positions) * frame_width, len(LEGEND) * PICTURE_WIDTH)
    sheet, draw = new_sheet(width, top + film_view.size[1])
    draw_legend(draw)
    for column, position in enumerate(positions):
        number, left = follow.numbers[position], column * frame_width
        draw_caption(draw, left, follow, position)
        views = [
            show(film_view, placed.picture(number), placed.area, follow.motions, position)
            for show, placed in ((show_source, source), (show_film, film))
        ]
        sheet.paste(views[0], (left, top))
        sheet.paste(views[1], (left + PICTURE_WIDTH, top))
    sheet.save(path, quality=90)
    return [follow.numbers[position] for position in positions]
