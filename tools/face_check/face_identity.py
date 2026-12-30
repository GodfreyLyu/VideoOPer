from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

from face_check.frame_choice import LEAST_TURN, LOOKING_DOWN
from face_check.identity_drift import measure_drift
from face_check.identity_models import (
    MISSING_MODELS,
    SETTINGS,
    compute_identity_vector,
    detect_faces,
    load_identity_models,
)
from face_check.verdicts import median_or_none

NO_REFERENCE_FACE = "Identity check skipped: YuNet found no clear face in the reference portraits or the angle bank."
LEAST_OVERLAP = 0.2


class AngleScore(NamedTuple):
    frames: int
    similarity: float
    has_references: bool


@dataclass
class IdentityScores:
    skipped: str | None = None
    frames: int = 0
    similarity: float | None = None
    by_angle: dict = field(default_factory=dict)
    drift: object = None


def angle_group(face):
    if face.is_front_view:
        return "front"
    if face.down > LOOKING_DOWN:
        return "looking down"
    if abs(face.turn) < LEAST_TURN:
        return "nearly front"
    return "turned left" if face.turn < 0 else "turned right"


def reliable_faces(rows):
    rows = np.asarray(rows, np.float32).reshape(-1, 15)
    is_sure = rows[:, -1] >= SETTINGS["least_score"]
    is_large = rows[:, 2:4].min(1) >= SETTINGS["smallest_face"]
    return rows[is_sure & is_large]


def box_overlap_ratio(row, box):
    x, y, width, height = box
    shared_width = min(row[0] + row[2], x + width) - max(row[0], x)
    shared_height = min(row[1] + row[3], y + height) - max(row[1], y)
    shared = max(shared_width, 0) * max(shared_height, 0)
    return shared / (row[2] * row[3] + width * height - shared)


def row_of_the_lead(rows, box):
    reliable = reliable_faces(rows)
    overlaps = np.array([box_overlap_ratio(row, box) for row in reliable])
    if not len(reliable) or overlaps.max() < LEAST_OVERLAP:
        return None
    return reliable[overlaps.argmax()]


def read_whole_picture(face):
    return cv2.imread(str(face.path))


def find_identity(face, models):
    picture = read_whole_picture(face)
    row = row_of_the_lead(detect_faces(models.detector, picture), face.box)
    return None if row is None else compute_identity_vector(models.recognizer, picture, row)


def references_at_angle(references, group):
    return [reference for reference in references if angle_group(reference) == group]


def compare_with_references(face, references):
    same_angle = references_at_angle(references, angle_group(face)) or references
    return float(max(reference.identity @ face.identity for reference in same_angle))


def score_face(face, references):
    if face.identity is None:
        return
    face.identity_similarity = compare_with_references(face, references)
    face.identity_compared_at_angle = bool(references_at_angle(references, angle_group(face)))


def score_by_angle(faces, references):
    groups = {}
    for face in faces:
        groups.setdefault(angle_group(face), []).append(face.identity_similarity)
    return {
        group: AngleScore(len(values), float(np.median(values)), bool(references_at_angle(references, group)))
        for group, values in sorted(groups.items())
    }


def summarize_identity(faces, references, are_images):
    found = [face for face in faces if face.identity is not None]
    vectors = np.array([face.identity for face in found])
    times, groups = [face.seconds for face in found], [angle_group(face) for face in found]
    drift = None if are_images else measure_drift(times, vectors, groups)
    similarity = median_or_none([face.identity_similarity for face in found if face.identity_compared_at_angle])
    return IdentityScores(None, len(found), similarity, score_by_angle(found, references), drift)


def check_identity(faces, references, are_images):
    models = load_identity_models()
    if models is None:
        return IdentityScores(skipped=MISSING_MODELS)
    for face in [*references, *faces]:
        face.identity = find_identity(face, models)
    known = [reference for reference in references if reference.identity is not None]
    if not known:
        return IdentityScores(skipped=NO_REFERENCE_FACE)
    for face in faces:
        score_face(face, known)
    return summarize_identity(faces, known, are_images)
