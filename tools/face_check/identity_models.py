from typing import NamedTuple

import cv2
import numpy as np

from shared.errors import Stop
from shared.project_config import CONFIG, CONFIG_NAME, PROJECT_FOLDER

SETTINGS = CONFIG["face"]["identity"]
DETECTOR_SIZE = (320, 320)
MISSING_MODELS = (
    "Identity check skipped: set face.identity.detector and face.identity.recognizer in "
    f"{CONFIG_NAME} to the files face_detection_yunet_2023mar.onnx and face_recognition_sface_2021dec.onnx "
    "from the OpenCV model zoo (github.com/opencv/opencv_zoo)."
)


class IdentityModels(NamedTuple):
    detector: object
    recognizer: object


def model_path(name):
    path = PROJECT_FOLDER / SETTINGS[name]
    if not path.is_file():
        raise Stop(f"cannot find the face model {path}, named in face.identity.{name} of {CONFIG_NAME}")
    return path


def create_face_detector(path):
    """Loads the YuNet face detector from an ONNX file with OpenCV."""
    return cv2.FaceDetectorYN.create(str(path), "", DETECTOR_SIZE, SETTINGS["least_score"])


def create_face_recognizer(path):
    """Loads the SFace face recognizer from an ONNX file with OpenCV."""
    return cv2.FaceRecognizerSF.create(str(path), "")


def load_model(create, name):
    path = model_path(name)
    try:
        return create(path)
    except cv2.error as error:
        raise Stop(
            f"cannot load the face model {path}. Use the ONNX file named in docs/config.md from the OpenCV model zoo"
        ) from error


def load_identity_models():
    if not SETTINGS["detector"] or not SETTINGS["recognizer"]:
        return None
    return IdentityModels(
        load_model(create_face_detector, "detector"), load_model(create_face_recognizer, "recognizer")
    )


def detect_faces(detector, picture):
    """Asks YuNet for the faces in the picture: one row of box, ten landmark numbers and score per face."""
    detector.setInputSize((picture.shape[1], picture.shape[0]))
    _, rows = detector.detect(picture)
    return np.zeros((0, 15), np.float32) if rows is None else rows


def compute_identity_vector(recognizer, picture, row):
    """Lets SFace align the face by its landmarks and returns its identity vector, scaled to length one."""
    vector = recognizer.feature(recognizer.alignCrop(picture, row)).flatten().astype(float)
    return vector / np.linalg.norm(vector)
