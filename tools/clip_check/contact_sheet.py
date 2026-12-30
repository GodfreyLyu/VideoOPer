from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from clip_check.clip_frames import WRISTS, visible
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from shared.project_config import CONFIG
from shared.sheet_drawing import (
    QUIET,
    SOURCE_ACCENT,
    WARNING,
    crop_and_resize,
    draw_fitted_text,
    draw_outlined_text,
    draw_text,
    new_sheet,
)
from vision.apple_vision import locate_people

COLUMNS = 6
COLUMN_WIDTH = 320
CAPTION_HEIGHT = 40
HANDS_HEIGHT = 250
FACE_HEIGHT = 320
GAP = 6
SOURCE_FACE_SIZE = 96
ROW_GAP = 8
MOST_MOMENTS = 11
SAME_MOMENT = 0.22
LONG_EVENT = 1.5
EVEN_SAMPLES = (3, 5, 7, 9, 13, 17, 23)
TITLE_COLOR = (240, 238, 230)
LEGEND_COLOR = (182, 191, 189)
LEGEND_WITH_SOURCE = (
    "Row 1: hands, source",
    "Row 2: hands, new clip",
    "Row 3: face, new clip",
    "    (small: source)",
    "Red: suspect moment",
    "Gray: evenly spaced",
)
LEGEND_WITHOUT_SOURCE = ("Row 1: hands", "Row 2: face", "Red: suspect moment", "Gray: evenly spaced")


@dataclass
class Moment:
    seconds: float
    kinds: set = field(default_factory=set)


def times_to_show(event):
    start, end, worst = event["from"], event["to"], event["at"]
    if end - start < LONG_EVENT or event["kind"] == "size":
        return [worst]
    farther_edge = start if worst - start > end - worst else end
    return [worst, (farther_edge + worst) / 2]


def add_suspect_moment(moments, seconds, kind):
    close = [moment for moment in moments if abs(moment.seconds - seconds) < SAME_MOMENT]
    if close:
        close[0].kinds.add(kind)
    elif len(moments) < MOST_MOMENTS:
        moments.append(Moment(seconds, {kind}))


def add_evenly_spaced_moments(moments, duration):
    spacing = min(0.35, duration / 16)
    for count in EVEN_SAMPLES:
        for seconds in (np.arange(count) + 0.5) * duration / count:
            is_apart = all(abs(moment.seconds - seconds) >= spacing for moment in moments)
            if is_apart and len(moments) < MOST_MOMENTS:
                moments.append(Moment(float(seconds)))


def choose_moments(events, duration):
    moments = []
    for event in sorted(events, key=lambda event: -event["weight"]):
        for seconds in times_to_show(event):
            add_suspect_moment(moments, seconds, event["kind"])
    add_evenly_spaced_moments(moments, duration)
    return sorted(moments, key=lambda moment: moment.seconds)


def crop_around(picture, center_x, center_y, width, height, size):
    left = min(max(0, center_x - width / 2), CANVAS_WIDTH - width)
    top = min(max(0, center_y - height / 2), CANVAS_HEIGHT - height)
    return crop_and_resize(picture, left, top, width, height, size)


class ContactSheet:
    def __init__(self, clip, source, hand_area, source_start):
        self.clip = clip
        self.source = source
        self.hand_area = hand_area
        self.source_start = source_start
        hand_rows = 2 if source else 1
        self.row_height = CAPTION_HEIGHT + HANDS_HEIGHT * hand_rows + FACE_HEIGHT
        self.image, self.draw = new_sheet(COLUMNS * COLUMN_WIDTH, 2 * self.row_height + ROW_GAP)

    def draw_legend(self, title):
        draw_text(self.draw, (14, 10), title[:26], 20, TITLE_COLOR)
        for number, line in enumerate(LEGEND_WITH_SOURCE if self.source else LEGEND_WITHOUT_SOURCE):
            draw_text(self.draw, (14, 52 + number * 32), line, 20, LEGEND_COLOR)
        if self.source:
            draw_text(self.draw, (14, 52 + 6 * 32), "Source footage, keep private", 20, SOURCE_ACCENT)

    def draw_reference_face(self, path):
        picture = Image.open(path).convert("RGB")
        faces = locate_people([path])[0].get("faces")
        guess = (picture.width * 0.25, picture.height * 0.1, picture.width * 0.5, picture.width * 0.5)
        x, y, width, height = faces[0]["box"] if faces else guess
        side = width * 1.9
        left, top = x + width / 2 - side / 2, y + height / 2 - side * 0.55
        face = crop_and_resize(picture, left, top, side, side, (FACE_HEIGHT - GAP, FACE_HEIGHT - GAP))
        self.image.paste(face, (GAP // 2, self.row_height - FACE_HEIGHT))
        caption = f"{CONFIG['face']['name']}: reference"
        draw_outlined_text(self.draw, (12, self.row_height - 34), caption, 20)

    def draw_moment(self, slot, moment):
        left = slot % COLUMNS * COLUMN_WIDTH
        top = slot // COLUMNS * (self.row_height + ROW_GAP)
        self.draw_caption(left, top, moment)
        top = self.draw_hands(left, top + CAPTION_HEIGHT, moment.seconds)
        self.draw_faces(left, top, moment.seconds)

    def draw_caption(self, left, top, moment):
        text = f"{moment.seconds:.2f}s"
        if self.source and self.source_start:
            text += f" (src {self.source_start + moment.seconds:.2f})"
        if moment.kinds:
            text += " " + ", ".join(sorted(moment.kinds))
        color = WARNING if moment.kinds else QUIET
        draw_fitted_text(self.draw, (left + 8, top + 8), text, COLUMN_WIDTH - 12, 18, color)

    def hands_to_show(self, seconds):
        clips = [self.clip, self.source] if self.source else [self.clip]
        wrists = visible(np.vstack([clip.joints[clip.frame_at(seconds), WRISTS] for clip in clips]))
        if not len(wrists):
            left, top, right, bottom = self.hand_area
            return (left + right) / 2, (top + bottom) / 2, 440
        center_x, center_y = wrists.mean(0)
        return center_x, center_y, min(CANVAS_WIDTH, max(440, np.ptp(wrists[:, 0]) + 260))

    def draw_hands(self, left, top, seconds):
        center_x, center_y, width = self.hands_to_show(seconds)
        height = width * HANDS_HEIGHT / COLUMN_WIDTH
        size = (COLUMN_WIDTH - GAP, HANDS_HEIGHT - GAP)
        for clip in (self.source, self.clip) if self.source else (self.clip,):
            hands = crop_around(clip.picture_at(seconds), center_x, center_y + 20, width, height, size)
            self.image.paste(hands, (left + GAP // 2, top))
            top += HANDS_HEIGHT
        return top

    def draw_faces(self, left, top, seconds):
        x, y, size = self.clip.head_near(seconds)
        side = min(CANVAS_WIDTH, max(220, size * 1.8))
        face_size = (FACE_HEIGHT - GAP, FACE_HEIGHT - GAP)
        face = crop_around(self.clip.picture_at(seconds), x, y, side, side, face_size)
        self.image.paste(face, (left + GAP // 2, top))
        if self.source:
            self.draw_source_face(left + GAP // 2, top, seconds)

    def draw_source_face(self, left, top, seconds):
        x, y, size = self.source.head_near(seconds)
        side = max(260, size * 1.9)
        small = (SOURCE_FACE_SIZE, SOURCE_FACE_SIZE)
        self.image.paste(crop_around(self.source.picture_at(seconds), x, y, side, side, small), (left, top))
        corner = (left + SOURCE_FACE_SIZE, top + SOURCE_FACE_SIZE)
        self.draw.rectangle((left, top, *corner), outline=SOURCE_ACCENT, width=2)


def write_contact_sheet(file, clip, source, hand_area, events, source_start, title, reference_face):
    moments = choose_moments(events, clip.duration)
    for frames in (clip, source) if source else (clip,):
        frames.keep_pictures_at([moment.seconds for moment in moments])
    sheet = ContactSheet(clip, source, hand_area, source_start)
    sheet.draw_legend(title)
    if reference_face:
        sheet.draw_reference_face(reference_face)
    for slot, moment in enumerate(moments, 1):
        sheet.draw_moment(slot, moment)
    sheet.image.save(file, quality=88)
    return [round(moment.seconds, 2) for moment in moments if moment.kinds]
