import base64
import tempfile
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from face_check.aligned_face import SIZE
from face_check.face_identity import check_identity
from vision.apple_vision import compute_image_features

SAME_POSE = 1.5
GRAY = 128
FACE_ROWS, FACE_COLUMNS = slice(20, 214), slice(30, 194)


@cache
def oval_mask():
    mask = np.zeros((SIZE, SIZE), np.float32)
    cv2.ellipse(mask, (112, 118), (66, 88), 0, 0, 360, 1, -1)
    return cv2.GaussianBlur(mask, (0, 0), 4)[..., None]


def save_face_without_background(face, file):
    picture = (face.picture * oval_mask() + GRAY * (1 - oval_mask())).astype(np.uint8)
    cv2.imwrite(str(file), picture[FACE_ROWS, FACE_COLUMNS])


def compute_face_features(faces):
    if not faces:
        return np.zeros((0, 1))
    with tempfile.TemporaryDirectory(prefix="check_face_") as folder:
        files = [Path(folder) / f"{number:04d}.png" for number in range(len(faces))]
        for face, file in zip(faces, files, strict=True):
            save_face_without_background(face, file)
        features = [np.frombuffer(base64.b64decode(text), np.float32) for text in compute_image_features(files)]
    features = np.stack(features)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def find_closest_angle(face, features, bank, bank_features):
    if not bank:
        return None, None
    distances = np.array([np.sqrt(((other.pose - face.pose) ** 2).sum()) for other in bank])
    same_angle = np.where(distances < SAME_POSE)[0]
    if not len(same_angle):
        return bank[int(distances.argmin())], None
    similarities = bank_features[same_angle] @ features
    closest = same_angle[similarities.argmax()]
    return bank[closest], float(bank_features[closest] @ features)


def score_portrait_features(faces, references, bank):
    face_features, reference_features, bank_features = map(compute_face_features, (faces, references, bank))
    for face, features in zip(faces, face_features, strict=True):
        face.similarity = float((reference_features @ features).max())
        face.closest_angle, face.same_angle_similarity = find_closest_angle(face, features, bank, bank_features)


def score_likeness(faces, references, bank, are_images):
    score_portrait_features(faces, references, bank)
    return check_identity(faces, references + bank, are_images)
