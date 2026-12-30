from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from face_check.aligned_face import EYES_TO_MOUTH, FEWEST_CHEEK_PIXELS, SIZE, cheek_band, cheeks_facing_camera
from face_check.source_footage import pair_with_source_faces
from face_check.verdicts import median_or_none

SKIN_AREAS = ("cheeks", "forehead")
FOREHEAD_HEIGHT = 0.4 * EYES_TO_MOUTH
ABOVE_BROWS = 4
BROW_INSET = 6
FINE_BLUR = 1.0
COARSE_BLUR = 4.0
TINY = 1e-3
MOST_DETAIL_DIFFERENCE = 1.15


class TextureRatio(NamedTuple):
    combined: float
    detail: float
    fine_share: float


class AreaTexture(NamedTuple):
    frames: int
    combined: float | None
    detail: float | None
    fine_share: float | None


def cheek_area(face):
    cheeks = cheeks_facing_camera(cheek_band(face.outline, face.lips), face.lips, face.turn)
    return np.logical_or.reduce(cheeks)


def forehead_area(brows):
    if not len(brows):
        return np.zeros((SIZE, SIZE), bool)
    left, right = brows[:, 0].min() + BROW_INSET, brows[:, 0].max() - BROW_INSET
    bottom = brows[:, 1].min() - ABOVE_BROWS
    rows, columns = np.ogrid[:SIZE, :SIZE]
    return (rows < bottom) & (rows >= bottom - FOREHEAD_HEIGHT) & (columns > left) & (columns < right)


def skin_areas(face):
    return {"cheeks": cheek_area(face), "forehead": forehead_area(face.brows)}


def gray_picture(face):
    return cv2.cvtColor(face.picture, cv2.COLOR_BGR2GRAY).astype(np.float32)


def detail_kept_in_alignment(face):
    return min(1.0, 1 / face.scale)


def have_similar_detail(face, source_face):
    kept = sorted((detail_kept_in_alignment(face), detail_kept_in_alignment(source_face)))
    return kept[1] / kept[0] <= MOST_DETAIL_DIFFERENCE


def measure_texture(gray, area):
    slightly_blurred = cv2.GaussianBlur(gray, (0, 0), FINE_BLUR)
    fine = gray - slightly_blurred
    coarse = slightly_blurred - cv2.GaussianBlur(gray, (0, 0), COARSE_BLUR)
    detail = cv2.Laplacian(gray, cv2.CV_32F)[area].var()
    fine_share = np.mean(fine[area] ** 2) / (np.mean(coarse[area] ** 2) + TINY)
    return np.array([detail, fine_share], float)


def texture_ratio(gray, area, source_gray, source_area):
    if area.sum() < FEWEST_CHEEK_PIXELS or source_area.sum() < FEWEST_CHEEK_PIXELS:
        return None
    detail, fine_share = (measure_texture(gray, area) + TINY) / (measure_texture(source_gray, source_area) + TINY)
    return TextureRatio(float(np.sqrt(detail * fine_share)), float(detail), float(fine_share))


def compare_skin(face, source_face):
    areas, source_areas = skin_areas(face), skin_areas(source_face)
    gray, source_gray = gray_picture(face), gray_picture(source_face)
    return {name: texture_ratio(gray, areas[name], source_gray, source_areas[name]) for name in SKIN_AREAS}


def summarize_ratios(ratios):
    known = [ratio for ratio in ratios if ratio is not None]
    medians = [median_or_none([getattr(ratio, measure) for ratio in known]) for measure in TextureRatio._fields]
    return AreaTexture(len(known), *medians)


@dataclass
class SkinCheck:
    source: object
    comparisons: list
    uneven_pairs: int = 0

    @property
    def ratios_by_area(self):
        return {area: summarize_ratios([ratios[area] for *_, ratios in self.comparisons]) for area in SKIN_AREAS}


def compare_skin_with_source(faces, source, clip_interval, folder):
    pairs = pair_with_source_faces(faces, source, clip_interval, folder)
    even = [(face, source_face) for face, source_face in pairs if have_similar_detail(face, source_face)]
    comparisons = [(face, source_face, compare_skin(face, source_face)) for face, source_face in even]
    return SkinCheck(source, comparisons, len(pairs) - len(even))
