import cv2
import numpy as np
from PIL import Image

from shared.sheet_drawing import PALE, QUIET, WARNING, draw_fitted_text, draw_text, new_sheet
from version_comparison.frame_choice import change_to_enlarge, choose_frames
from version_comparison.old_on_new import covered_by_old, lay_old_on_new

LEGEND_WIDTH = 210
COLUMN_WIDTH = 300
CAPTION_HEIGHT = 40
CLOSE_UP_SIZE = COLUMN_WIDTH // 2
CLOSE_UP_SHARE = 0.12
GAP = 6
BRIGHTNESS_BEHIND_CHANGES = 0.35
CHANGE_COLOR = (255, 70, 60)
PROTECTED_COLOR = (70, 220, 130)
CHANGE_GROWTH = 180
UNCOVERED_COLOR = (230, 190, 60)
STRIPES_ACROSS = 24
UNCOVERED_LEGEND = "striped: not compared"
LEGEND = ("Old version", "New version", "Changes", "Worst place")
LEGEND_DETAILS = ("", "", "red: changed, green: protected", "old and new, enlarged")


def grow(mask, width):
    size = max(3, width // CHANGE_GROWTH)
    return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def outline(mask, width):
    return grow(mask, width) & ~mask


def mark_uncovered(picture, covered):
    rows, columns = np.indices(covered.shape)
    period = max(8, covered.shape[1] // STRIPES_ACROSS)
    marked = picture.copy()
    marked[~covered & ((rows + columns) % period < period // 2)] = UNCOVERED_COLOR
    return marked


def draw_changes(new_picture, changed, protected, covered):
    width = new_picture.shape[1]
    picture = mark_uncovered((new_picture * BRIGHTNESS_BEHIND_CHANGES).astype(np.uint8), covered)
    for area in protected:
        picture[outline(area, width)] = PROTECTED_COLOR
    picture[grow(changed, width)] = CHANGE_COLOR
    return picture


def crop_square(picture, center, size):
    height, width = picture.shape[:2]
    left = min(max(0, center[0] - size // 2), width - size)
    top = min(max(0, center[1] - size // 2), height - size)
    return picture[top : top + size, left : left + size]


def resized(picture, size):
    return Image.fromarray(picture).resize(size, Image.LANCZOS)


class ContactSheet:
    def __init__(self, picture_shape, frame_count):
        self.picture_size = (COLUMN_WIDTH, round(COLUMN_WIDTH * picture_shape[0] / picture_shape[1]))
        self.row_tops = [CAPTION_HEIGHT + row * (self.picture_size[1] + GAP) for row in range(len(LEGEND))]
        width = LEGEND_WIDTH + frame_count * (COLUMN_WIDTH + GAP)
        self.image, self.draw = new_sheet(width, self.row_tops[-1] + CLOSE_UP_SIZE)

    def draw_legend(self, has_uncovered):
        legend_details = (UNCOVERED_LEGEND, *LEGEND_DETAILS[1:]) if has_uncovered else LEGEND_DETAILS
        for top, title, details in zip(self.row_tops, LEGEND, legend_details, strict=True):
            draw_text(self.draw, (12, top + 8), title, 20, PALE)
            draw_fitted_text(self.draw, (12, top + 38), details, LEGEND_WIDTH - 20, 16, QUIET)

    def draw_close_ups(self, left, pictures, place):
        size = int(min(pictures[0].shape[:2]) * CLOSE_UP_SHARE) + 1
        for number, picture in enumerate(pictures):
            close_up = resized(crop_square(picture, place, size), (CLOSE_UP_SIZE, CLOSE_UP_SIZE))
            self.image.paste(close_up, (left + number * CLOSE_UP_SIZE, self.row_tops[-1]))

    def draw_frame(self, column, number, pictures, is_damaged, change):
        left = LEGEND_WIDTH + column * (COLUMN_WIDTH + GAP)
        draw_text(self.draw, (left + 4, 8), f"Frame {number}", 20, WARNING if is_damaged else QUIET)
        for top, picture in zip(self.row_tops, pictures, strict=False):
            self.image.paste(resized(picture, self.picture_size), (left, top))
        if change:
            self.draw_close_ups(left, pictures[:2], change.worst_place)


def pictures_to_show(old, new, number, areas, rule, old_on_new):
    old_picture, new_picture = [next(version.pictures([number])) for version in (old, new)]
    old_picture = lay_old_on_new(old_on_new, number, old_picture, new_picture)
    shape = new_picture.shape[:2]
    covered = covered_by_old(old_on_new, shape)
    changed = rule.measure(old_picture, new_picture, covered) > rule.largest_allowed
    protected = [area.in_frame(number, shape) for area in areas]
    changes_picture = draw_changes(new_picture, changed, protected, covered)
    return mark_uncovered(old_picture, covered), new_picture, changes_picture


def write_contact_sheet(path, old, new, numbers, areas, changes, rule):
    frames = choose_frames(changes, numbers)
    shown = [pictures_to_show(old, new, number, areas, rule, changes.old_on_new) for number in frames]
    sheet = ContactSheet(shown[0][0].shape, len(frames))
    sheet.draw_legend(changes.old_on_new and not changes.old_on_new.covered.all())
    for column, (number, pictures) in enumerate(zip(frames, shown, strict=True)):
        is_damaged = number in changes.damaged_frames
        sheet.draw_frame(column, number, pictures, is_damaged, change_to_enlarge(changes, number))
    sheet.image.save(path, quality=90)
    return frames
