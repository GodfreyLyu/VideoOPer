from dataclasses import dataclass, field

import cv2
import numpy as np

from face_check.frame_choice import LOOKING_DOWN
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
    return "turned left" if face.turn < 0 else "turned right"


def largest_reliable_face(rows):
    rows = np.asarray(rows, np.float32).reshape(-1, 15)
    is_sure = rows[:, -1] >= SETTINGS["least_score"]
    is_large = rows[:, 2:4].min(1) >= SETTINGS["smallest_face"]
    reliable = rows[is_sure & is_large]
    return reliable[(reliable[:, 2] * reliable[:, 3]).argmax()] if len(reliable) else None


def read_whole_picture(face):
    return cv2.imread(str(face.path))


def find_identity(face, models):
    picture = read_whole_picture(face)
    row = largest_reliable_face(detect_faces(models.detector, picture))
    return None if row is None else compute_identity_vector(models.recognizer, picture, row)


def references_at_angle(references, group):
    return [reference for reference in references if angle_group(reference) == group] or references


def compare_with_references(face, references):
    if face.identity is None:
        return None
    same_angle = references_at_angle(references, angle_group(face))
    return float(max(reference.identity @ face.identity for reference in same_angle))


def median_by_angle(faces):
    groups = {}
    for face in faces:
        groups.setdefault(angle_group(face), []).append(face.identity_similarity)
    return {group: (len(values), float(np.median(values))) for group, values in sorted(groups.items())}


def summarize_identity(faces, are_images):
    found = [face for face in faces if face.identity is not None]
    vectors = np.array([face.identity for face in found])
    drift = None if are_images else measure_drift([face.seconds for face in found], vectors)
    similarity = median_or_none([face.identity_similarity for face in found])
    return IdentityScores(None, len(found), similarity, median_by_angle(found), drift)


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
        face.identity_similarity = compare_with_references(face, known)
    return summarize_identity(faces, are_images)
