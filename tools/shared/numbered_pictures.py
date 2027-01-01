import re
from pathlib import Path

import cv2

from shared.errors import Stop

LOSSLESS_TYPES = (".png", ".tif", ".tiff", ".bmp")
PICTURE_TYPES = (*LOSSLESS_TYPES, ".jpg", ".jpeg", ".webp")


def last_number_in_name(path):
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else None


def find_numbered_pictures(folder):
    pictures = {}
    for path in sorted(Path(folder).iterdir()):
        number = last_number_in_name(path)
        if number is None or path.suffix.lower() not in PICTURE_TYPES:
            continue
        if number in pictures:
            raise Stop(f"{folder} has two pictures with the number {number}: {pictures[number].name} and {path.name}")
        pictures[number] = path
    if not pictures:
        raise Stop(f"{folder} has no numbered pictures")
    return dict(sorted(pictures.items()))


def read_picture(path, color_mode=cv2.IMREAD_COLOR_RGB):
    picture = cv2.imread(str(path), color_mode)
    if picture is None:
        raise Stop(f"cannot read the picture {path}")
    return picture


class PictureFolder:
    def __init__(self, path):
        self.path = Path(path)
        self.files = find_numbered_pictures(path)
        self.numbers = list(self.files)
        self.is_lossless = all(file.suffix.lower() in LOSSLESS_TYPES for file in self.files.values())

    def pictures(self, numbers):
        for number in numbers:
            yield read_picture(self.files[number])
