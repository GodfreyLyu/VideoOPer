from PIL import Image

from face_check.verdicts import has_deep_cheek_lines, is_doubtful
from shared.sheet_drawing import (
    PALE,
    WARNING,
    crop_and_resize,
    draw_fitted_text,
    draw_outlined_text,
    draw_text,
    new_sheet,
)

COLUMNS = 6
FEWEST_COLUMNS = 3
COLUMN_WIDTH = 316
HEADER_HEIGHT = 44
CAPTION_HEIGHT = 36
FACE_SIZE = 310
SMALL_SIZE = 152
ROW_HEIGHT = CAPTION_HEIGHT + FACE_SIZE + SMALL_SIZE + 30
AROUND_FACE = 1.55
TITLE_COLOR = (222, 226, 222)
EXPLANATION = "Large: this frame. Below left: portrait. Below right: closest approved angle"


def crop_face(face, size):
    x, y, width, height = face.box
    side = width * AROUND_FACE
    picture = Image.open(face.path).convert("RGB")
    return crop_and_resize(picture, x + width / 2 - side / 2, y + height / 2 - side * 0.52, side, side, (size, size))


def describe_scores(face):
    if face.identity_similarity is not None:
        text = f"SFace {face.identity_similarity:.2f}"
    elif face.is_front_view:
        text = f"portrait {face.similarity:.2f}"
    elif face.same_angle_similarity:
        text = f"same angle {face.same_angle_similarity:.2f}"
    else:
        text = "no such angle"
    return text if face.cheek_lines is None else f"{text}  lines {face.cheek_lines:.1f}"


def describe_moment(face, reasons, are_images):
    if are_images:
        return f"{face.seconds}. {face.path.stem[-24:]}"
    return f"{face.seconds:.2f}s " + ", ".join(sorted(reasons))


def needs_attention(face, reasons, are_images):
    return "speaking" in reasons and has_deep_cheek_lines(face) or is_doubtful(face, are_images)


def draw_face(sheet, draw, left, top, face, portrait, caption, color):
    draw_fitted_text(draw, (left + 4, top + 7), caption, COLUMN_WIDTH - 12, 18, color)
    sheet.paste(crop_face(face, FACE_SIZE), (left, top + CAPTION_HEIGHT))
    small_top = top + CAPTION_HEIGHT + FACE_SIZE + 4
    sheet.paste(portrait, (left, small_top))
    if face.closest_angle is not None:
        sheet.paste(crop_face(face.closest_angle, SMALL_SIZE), (left + SMALL_SIZE + 6, small_top))
    draw_outlined_text(draw, (left + 4, top + CAPTION_HEIGHT + 4), describe_scores(face), 17)


def write_contact_sheet(file, chosen, reference, title, are_images):
    columns = COLUMNS if len(chosen) >= COLUMNS else max(FEWEST_COLUMNS, len(chosen))
    rows = (len(chosen) + COLUMNS - 1) // COLUMNS
    sheet, draw = new_sheet(columns * COLUMN_WIDTH, HEADER_HEIGHT + rows * ROW_HEIGHT)
    draw_text(draw, (10, 11), f"{title[:22]}    {EXPLANATION}", 19, TITLE_COLOR)
    portrait = crop_face(reference, SMALL_SIZE)
    for slot, (face, reasons) in enumerate(chosen):
        left = slot % COLUMNS * COLUMN_WIDTH + 3
        top = HEADER_HEIGHT + slot // COLUMNS * ROW_HEIGHT
        color = WARNING if needs_attention(face, reasons, are_images) else PALE
        caption = describe_moment(face, reasons, are_images)
        draw_face(sheet, draw, left, top, face, portrait, caption, color)
    sheet.save(file, quality=90)
