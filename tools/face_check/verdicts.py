from dataclasses import dataclass

import numpy as np

from shared.project_config import CONFIG

LIKE = CONFIG["face"]["like"]
UNLIKE = CONFIG["face"]["unlike"]
SAME_ANGLE = CONFIG["face"]["same_angle"]
DEEP_LINES = CONFIG["face"]["mark"]
BORDERLINE_MARGIN = 0.015
FEWEST_FRAMES = 3
FEWEST_FRONT_SHARE = 0.05


def has_deep_cheek_lines(face):
    return (face.cheek_lines or 0) > DEEP_LINES


def is_doubtful(face, is_image):
    return face.is_front_view and face.similarity < (LIKE if is_image else UNLIKE)


def median_or_none(values):
    return float(np.median(values)) if len(values) else None


@dataclass
class ClipScores:
    faces: int
    front_frames: int
    front_similarity: float | None
    other_angles: int
    same_angle_similarity: float | None
    speaking_frames: int
    frames_with_lines: int
    cheek_lines: float | None

    @property
    def has_enough_front_views(self):
        return self.front_frames >= max(FEWEST_FRAMES, FEWEST_FRONT_SHARE * self.faces)


def summarize_faces(faces):
    front = [face.similarity for face in faces if face.is_front_view]
    other = [face.same_angle_similarity for face in faces if not face.is_front_view and face.same_angle_similarity]
    speaking = [face for face in faces if face.is_speaking]
    lines = [face.cheek_lines for face in speaking if face.cheek_lines is not None]
    return ClipScores(
        faces=len(faces),
        front_frames=len(front),
        front_similarity=median_or_none(front),
        other_angles=len(other),
        same_angle_similarity=median_or_none(other),
        speaking_frames=len(speaking),
        frames_with_lines=len(lines),
        cheek_lines=median_or_none(lines),
    )


def judge_front_views(scores):
    if not scores.front_frames or not scores.has_enough_front_views:
        return []
    similarity = scores.front_similarity
    if similarity < UNLIKE:
        return [
            f"front views score only {similarity:.2f} against the portrait, below {UNLIKE}. "
            "**The face or the style may have changed**"
        ]
    if similarity < LIKE:
        return [
            f"front views score {similarity:.2f} against the portrait, which is borderline. "
            "Look closely whether it is the same person"
        ]
    return []


def judge_other_angles(scores):
    if scores.other_angles < FEWEST_FRAMES or scores.same_angle_similarity >= SAME_ANGLE:
        return []
    return [
        f"side views and lowered heads score only {scores.same_angle_similarity:.2f} against the same angles "
        "in the approved film. **The face or the style may have changed**"
    ]


def judge_cheek_lines(scores):
    if scores.frames_with_lines < FEWEST_FRAMES or scores.cheek_lines <= DEEP_LINES:
        return []
    return [
        f"cheek lines while speaking are deep ({scores.cheek_lines:.1f}, above {DEEP_LINES}). "
        "**Look closely at nasolabial folds and hollow cheeks**"
    ]


def judge_clip(scores):
    return judge_front_views(scores) + judge_other_angles(scores) + judge_cheek_lines(scores)


def judge_image(face):
    if not face.is_front_view:
        verdict = "not a front view, judge by eye"
    elif face.similarity >= LIKE:
        verdict = "looks like the same person"
    elif face.similarity >= UNLIKE + BORDERLINE_MARGIN:
        verdict = "borderline, look closely"
    else:
        verdict = "may be another face"
    return verdict + (", deep cheek lines" if has_deep_cheek_lines(face) else "")


def judge_images(faces):
    return [
        f"image {face.seconds}, {face.path.name}: {judge_image(face)}"
        for face in faces
        if is_doubtful(face, is_image=True) or has_deep_cheek_lines(face)
    ]
