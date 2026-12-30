from pathlib import Path

import cv2
import numpy as np

SIZE = 224
EYES_CENTER = np.array([112.0, 92.0])
EYES_TO_MOUTH = 68
MOUTH_OPEN = 0.08
TURNED = 0.03
FEWEST_CHEEK_PIXELS = 150
POSE_UNITS = np.array([0.08, 0.07, 0.12, 0.12])


def center_of(points):
    return np.array(points, float).mean(0)


class FacePlacement:
    def __init__(self, landmarks):
        eyes = sorted((center_of(landmarks["le"]), center_of(landmarks["re"])), key=lambda eye: eye[0])
        middle = (eyes[0] + eyes[1]) / 2
        to_mouth = center_of(landmarks["lips"]) - middle
        height = np.hypot(*to_mouth)
        angle = np.pi / 2 - np.arctan2(to_mouth[1], to_mouth[0])
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        self.scale = EYES_TO_MOUTH / height
        self.rotation = self.scale * turn
        self.shift = EYES_CENTER - self.rotation @ middle
        self.eye_distance = np.hypot(*(eyes[1] - eyes[0])) / height

    def move_points(self, points):
        return np.array(points, float) @ self.rotation.T + self.shift

    def move_picture(self, picture):
        return cv2.warpAffine(
            picture,
            np.c_[self.rotation, self.shift],
            (SIZE, SIZE),
            flags=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )


def dark_line_depth(picture):
    brightness = np.log(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32) + 12)
    difference = cv2.GaussianBlur(brightness, (0, 0), 1.5) - cv2.GaussianBlur(brightness, (0, 0), 5)
    return np.maximum(-difference, 0)


def cheek_band(outline, lips):
    face = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(face, [np.round(outline).astype(np.int32)], 1)
    inside = cv2.erode(face, np.ones((13, 13), np.uint8)) > 0
    rows = np.arange(SIZE)[:, None]
    mouth = lips[:, 1].mean()
    return inside & (rows > mouth - 34) & (rows < mouth + 16)


def cheeks_facing_camera(band, lips, turn):
    columns = np.arange(SIZE)[None]
    left = band & (lips[:, 0].min() - columns > 5)
    right = band & (columns - lips[:, 0].max() > 5)
    if turn > TURNED:
        return [left]
    return [right] if turn < -TURNED else [left, right]


def move_brows(placement, landmarks):
    brows = landmarks.get("lb", []) + landmarks.get("rb", [])
    return placement.move_points(brows) if brows else np.zeros((0, 2))


def measure_cheek_lines(picture, outline, lips, turn):
    depth = dark_line_depth(picture)
    cheeks = cheeks_facing_camera(cheek_band(outline, lips), lips, turn)
    lines = [float(np.percentile(depth[cheek], 97) * 100) for cheek in cheeks if cheek.sum() > FEWEST_CHEEK_PIXELS]
    return min(lines) if lines else None


class AlignedFace:
    identity = None
    identity_similarity = None
    identity_compared_at_angle = False

    def __init__(self, path, landmarks, seconds=0):
        placement = FacePlacement(landmarks)
        nose = placement.move_points(landmarks["nose"]).mean(0)
        self.path = Path(path)
        self.seconds = seconds
        self.box = landmarks["box"]
        self.scale = placement.scale
        self.picture = placement.move_picture(cv2.imread(str(path)))
        self.eye_distance = placement.eye_distance
        self.turn = (nose[0] - EYES_CENTER[0]) / EYES_TO_MOUTH
        self.down = (nose[1] - EYES_CENTER[1]) / EYES_TO_MOUTH
        self.mouth_opening = self.measure_mouth_opening(placement, landmarks["mouth"])
        self.outline = placement.move_points(landmarks["contour"])
        self.lips = placement.move_points(landmarks["lips"])
        self.brows = move_brows(placement, landmarks)
        self.cheek_lines = measure_cheek_lines(self.picture, self.outline, self.lips, self.turn)

    @staticmethod
    def measure_mouth_opening(placement, inner_lips):
        return np.ptp(placement.move_points(inner_lips)[:, 1]) / EYES_TO_MOUTH if inner_lips else 0

    @property
    def is_front_view(self):
        return bool(abs(self.turn) < 0.05 and 0.53 < self.down < 0.615 and 0.76 < self.eye_distance < 0.97)

    @property
    def is_speaking(self):
        return self.mouth_opening >= MOUTH_OPEN

    @property
    def pose(self):
        return np.array([self.turn, self.down, self.eye_distance, self.mouth_opening]) / POSE_UNITS
