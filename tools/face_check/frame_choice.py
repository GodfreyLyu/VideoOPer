import numpy as np

from shared.project_config import CONFIG

DEEP_LINES = CONFIG["face"]["mark"]
MOST_FRAMES = 12
MOST_IMAGES = 24
LEAST_SPACING = 0.12
SAME_MOMENT = 0.05
LEAST_TURN = 0.09
USUAL_EYE_DISTANCE = 0.8
LOOKING_DOWN = 0.61


class FrameChoice:
    def __init__(self, faces):
        self.faces = faces
        self.reasons = {}

    def close_choice(self, seconds):
        close = (i for i in self.reasons if abs(self.faces[i].seconds - seconds) < LEAST_SPACING)
        return next(close, None)

    def take(self, candidates, reason, wanted):
        for candidate in candidates:
            if wanted == 0 or len(self.reasons) >= MOST_FRAMES:
                return
            seconds = self.faces[candidate].seconds
            close = self.close_choice(seconds)
            if close is None:
                self.reasons[candidate] = {reason}
                wanted -= 1
            elif abs(self.faces[close].seconds - seconds) < SAME_MOMENT:
                self.reasons[close].add(reason)
                wanted -= 1

    def in_time_order(self):
        chosen = sorted(self.reasons, key=lambda i: self.faces[i].seconds)
        return [(self.faces[i], self.reasons[i]) for i in chosen]


def turning_away(face):
    return abs(face.turn) + max(0, USUAL_EYE_DISTANCE - face.eye_distance)


def ranked(faces, measure, least=None):
    values = np.array([measure(face) for face in faces], float)
    return [i for i in np.argsort(-values) if least is None or values[i] > least]


def least_alike(faces):
    judged_by_identity = [i for i, face in enumerate(faces) if face.identity_compared_at_angle]
    if judged_by_identity:
        return sorted(judged_by_identity, key=lambda i: faces[i].identity_similarity)
    return [i for i in ranked(faces, lambda face: -face.similarity) if faces[i].is_front_view]


def choose_frames(faces):
    choice = FrameChoice(faces)
    speaking = [i for i, face in enumerate(faces) if face.is_speaking]
    choice.take(sorted(speaking, key=lambda i: -(faces[i].cheek_lines or 0)), "speaking", 3)
    choice.take(sorted(speaking, key=lambda i: -faces[i].mouth_opening), "speaking", 2)
    choice.take(ranked(faces, turning_away, LEAST_TURN), "turning", 2)
    choice.take(ranked(faces, lambda face: face.down, LOOKING_DOWN), "looking down", 2)
    choice.take(ranked(faces, lambda face: face.cheek_lines or 0, DEEP_LINES), "cheek lines", 2)
    choice.take(least_alike(faces), "least alike", 1)
    for count in (5, 9, 17, 33):
        choice.take([int(i) for i in np.linspace(0, len(faces) - 1, count)], "sample", MOST_FRAMES)
    return choice.in_time_order()


def choose_images(faces):
    return [(face, set()) for face in faces[:MOST_IMAGES]]
