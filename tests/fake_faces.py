import base64
from unittest import mock

import numpy as np
from PIL import Image

EYES = np.array([360, 400])
EYES_TO_MOUTH = 100


def draw_portrait(path):
    noise = np.random.default_rng(3).integers(90, 170, (80, 45, 3), dtype=np.uint8)
    Image.fromarray(noise).resize((720, 1280)).save(path)
    return path


def ellipse(center, width, height):
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    return (np.array(center) + np.c_[np.cos(angles) * width / 2, np.sin(angles) * height / 2]).tolist()


def face_landmarks(turn=0.0, down=0.57, mouth_opening=0.0, eye_distance=0.86, confidence=0.9):
    eyes_x, eyes_y = EYES
    half_distance = eye_distance * EYES_TO_MOUTH / 2
    mouth = (eyes_x, eyes_y + EYES_TO_MOUTH)
    return {
        "conf": confidence,
        "box": [260, 320, 200, 240],
        "le": ellipse((eyes_x - half_distance, eyes_y), 30, 12),
        "re": ellipse((eyes_x + half_distance, eyes_y), 30, 12),
        "nose": ellipse((eyes_x + turn * EYES_TO_MOUTH, eyes_y + down * EYES_TO_MOUTH), 20, 40),
        "lips": ellipse(mouth, 60, 24),
        "mouth": ellipse(mouth, 40, mouth_opening * EYES_TO_MOUTH),
        "contour": ellipse((eyes_x, eyes_y + 40), 190, 260),
    }


def encode_features(numbers):
    return base64.b64encode(np.array(numbers, np.float32).tobytes()).decode()


def fake_landmarks(describe):
    return mock.patch(
        "face_check.face_finder.find_face_landmarks",
        lambda files: [describe(number, file) for number, file in enumerate(files)],
    )


def fake_features(numbers_for_each_call):
    calls = iter(numbers_for_each_call)

    def compute(files):
        numbers = next(calls)
        return [encode_features(numbers) for _ in files]

    return mock.patch("face_check.likeness.compute_image_features", compute)
