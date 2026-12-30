from PIL import Image, ImageDraw, ImageFont

from shared.fonts import font_file

BACKGROUND = (18, 26, 28)
WARNING = (255, 122, 107)
PALE = (190, 198, 196)
QUIET = (160, 170, 168)
SOURCE_ACCENT = (211, 180, 135)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
SMALLEST_TEXT = 10


def new_sheet(width, height):
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    return sheet, ImageDraw.Draw(sheet)


def font_of_size(size):
    return ImageFont.truetype(font_file(), size)


def draw_text(draw, position, text, size, color):
    draw.text(position, text, font=font_of_size(size), fill=color)


def draw_outlined_text(draw, position, text, size):
    draw.text(position, text, font=font_of_size(size), fill=WHITE, stroke_width=2, stroke_fill=BLACK)


def draw_fitted_text(draw, position, text, width, size, color):
    while size > SMALLEST_TEXT and draw.textlength(text, font=font_of_size(size)) > width:
        size -= 1
    draw_text(draw, position, text, size, color)


def crop_and_resize(image, left, top, width, height, size):
    box = (round(left), round(top), round(left + width), round(top + height))
    return image.crop(box).resize(size, Image.LANCZOS)
