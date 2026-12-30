from dataclasses import dataclass

import numpy as np

from shared.project_config import CONFIG

LIKE = CONFIG["face"]["like"]
UNLIKE = CONFIG["face"]["unlike"]
SAME_ANGLE = CONFIG["face"]["same_angle"]
DEEP_LINES = CONFIG["face"]["mark"]
IDENTITY_SAME = CONFIG["face"]["identity"]["same"]
DECLINE = CONFIG["face"]["identity"]["decline"]
SMOOTH_SKIN = CONFIG["face"]["skin"]["smooth"]
ROUGH_SKIN = CONFIG["face"]["skin"]["rough"]
BORDERLINE_MARGIN = 0.015
FEWEST_FRAMES = 3
FEWEST_FRONT_SHARE = 0.05


def has_deep_cheek_lines(face):
    return (face.cheek_lines or 0) > DEEP_LINES


def is_another_identity(face):
    return face.identity_compared_at_angle and face.identity_similarity < IDENTITY_SAME


def is_doubtful(face, is_image):
    if face.identity_compared_at_angle:
        return is_another_identity(face)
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


def judge_identity_by_angle(identity):
    return [
        f"{group} views score {similarity:.2f} against the references with SFace, below {IDENTITY_SAME}. "
        "**It may be another person**"
        for group, (count, similarity, has_references) in identity.by_angle.items()
        if has_references and count >= FEWEST_FRAMES and similarity < IDENTITY_SAME
    ]


def judge_drift(drift):
    if drift is None or drift.decline is None:
        return []
    notes = [
        f"the face changes suddenly at {seconds:.2f} s, its SFace similarity to the start falls by {size:.2f}. "
        "**Look at the frames around it**"
        for seconds, size in drift.drops
    ]
    if drift.decline >= DECLINE:
        notes.append(
            f"the face drifts away from how it looks at the start, its SFace similarity falls by {drift.decline:.2f} "
            "without a sudden change. **Compare the first and the last frames**"
        )
    return notes


def judge_identity(identity):
    return [] if identity.skipped else judge_identity_by_angle(identity) + judge_drift(identity.drift)


def judge_skin_area(area, count, ratio):
    if count < FEWEST_FRAMES or SMOOTH_SKIN <= ratio <= ROUGH_SKIN:
        return []
    advice = "It may look waxy or plastic" if ratio < SMOOTH_SKIN else "Look for extra wrinkles or noise"
    return [
        f"the skin on the {area} has {ratio:.2f} times the fine detail of the source at the same moments. **{advice}**"
    ]


def judge_skin(skin):
    if skin is None:
        return []
    by_area = skin.ratios_by_area.items()
    return [note for area, summary in by_area for note in judge_skin_area(area, summary.frames, summary.combined)]


def judge_portrait_features(face):
    if not face.is_front_view:
        return "not a front view, judge by eye"
    if face.similarity >= LIKE:
        return "looks like the same person"
    if face.similarity >= UNLIKE + BORDERLINE_MARGIN:
        return "borderline, look closely"
    return "may be another face"


def judge_identity_of_image(face):
    if not face.identity_compared_at_angle:
        return "SFace has no reference at this angle"
    return "SFace sees another person" if is_another_identity(face) else "SFace sees the same person"


def judge_image(face):
    verdict = judge_portrait_features(face)
    if face.identity_similarity is not None:
        verdict = f"{judge_identity_of_image(face)}; portrait features: {verdict}"
    return verdict + (", deep cheek lines" if has_deep_cheek_lines(face) else "")


def judge_images(faces):
    return [
        f"image {face.seconds}, {face.path.name}: {judge_image(face)}"
        for face in faces
        if is_doubtful(face, is_image=True) or has_deep_cheek_lines(face)
    ]
