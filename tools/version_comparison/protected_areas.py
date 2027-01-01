import re
from pathlib import Path

import cv2
import numpy as np

from shared.errors import Stop
from shared.frame_numbers import require_numbers
from shared.numbered_pictures import find_numbered_pictures, read_picture

PROTECTED_FROM = 128


def read_mask(path, shape):
    mask = read_picture(path, cv2.IMREAD_GRAYSCALE)
    if mask.shape != shape:
        raise Stop(f"the mask {path} is {mask.shape[1]}x{mask.shape[0]}, the pictures are {shape[1]}x{shape[0]}")
    return mask >= PROTECTED_FROM


class ProtectedBox:
    def __init__(self, name, edges):
        self.name = name
        self.edges = edges

    def require_masks(self, numbers):
        pass

    def in_frame(self, number, shape):
        left, top, right, bottom = self.edges
        if not (left < right <= shape[1] and top < bottom <= shape[0]):
            raise Stop(f"the box of {self.name} is not within {shape[1]}x{shape[0]}")
        area = np.zeros(shape, bool)
        area[top:bottom, left:right] = True
        return area


class SameMaskForAllFrames:
    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.mask = None

    def require_masks(self, numbers):
        pass

    def in_frame(self, number, shape):
        if self.mask is None:
            self.mask = read_mask(self.path, shape)
        return self.mask


class MaskForEachFrame:
    def __init__(self, name, folder):
        self.name = name
        self.folder = folder
        self.files = find_numbered_pictures(folder)

    def require_masks(self, numbers):
        require_numbers(self.folder, self.files, numbers)

    def in_frame(self, number, shape):
        return read_mask(self.files[number], shape)


def parse_protected_area(text):
    name, _, place = text.partition("=")
    if not name or not place:
        raise Stop(f"a protected area must look like hands=masks/hands or hands=100,600,400,900, not {text}")
    if re.fullmatch(r"\d+(,\d+){3}", place):
        return ProtectedBox(name, [int(edge) for edge in place.split(",")])
    path = Path(place)
    if not path.exists():
        raise Stop(f"cannot find the mask {place} of {name}")
    return MaskForEachFrame(name, path) if path.is_dir() else SameMaskForAllFrames(name, path)


def parse_protected_areas(texts):
    areas = [parse_protected_area(text) for text in texts]
    names = [area.name for area in areas]
    if len(set(names)) < len(names):
        raise Stop("every protected area needs its own name")
    return areas
