from face_check.identity_drift import DROP
from face_check.verdicts import (
    DECLINE,
    DEEP_LINES,
    IDENTITY_SAME,
    LIKE,
    ROUGH_SKIN,
    SMOOTH_SKIN,
    UNLIKE,
    judge_image,
)
from shared.project_config import CONFIG
from shared.wording import counted

NAME = CONFIG["face"]["name"]
QUESTIONS = (
    f"For a person to decide: {CONFIG['face']['expect'] or 'does the age look right'}; are there extra wrinkles, "
    "creases by the mouth or hollow cheeks while speaking, turning or looking down; is it the same person."
)
THRESHOLDS = f"Below {LIKE} look closely, below {UNLIKE} it is probably another face"
NO_SOURCE = "Skin texture not compared: name the source footage with --source."
NO_SOURCE_FACE = (
    "Skin texture not compared: no face found in the source at those moments, check --source-from and --source-to."
)
UNEVEN_FACES = "Skin texture not compared: the face in the source is much larger or smaller at those moments."


def number_or_none(value, digits):
    return "none" if value is None else f"{value:.{digits}f}"


def list_notes(notes, noun, all_clear):
    if not notes:
        return [all_clear]
    return [f"**{counted(len(notes), noun)} to look at.**", "", *(f"- {note}" for note in notes)]


def describe_angle(group, score):
    missing = "" if score.has_references else " (no reference at this angle, not judged)"
    return f"{group} {score.similarity:.2f}{missing}"


def describe_angles(by_angle):
    return ", ".join(describe_angle(group, score) for group, score in by_angle.items())


def frames_with_references(by_angle):
    return sum(score.frames for score in by_angle.values() if score.has_references)


def identity_rows(identity):
    if identity.skipped:
        return []
    judged = counted(frames_with_references(identity.by_angle), "frame")
    found = f"{number_or_none(identity.similarity, 2)} ({judged} at angles with references)"
    angles = describe_angles(identity.by_angle)
    return [
        f"| Identity against the references, SFace | {found}{', ' + angles if angles else ''} "
        f"| Below {IDENTITY_SAME} it is probably another person. Each angle is compared with references at that angle, "
        "angles without one are shown but not judged |",
        *drift_rows(identity.drift),
    ]


def describe_changes(drift):
    if drift.decline is None:
        return "too few frames to judge drops and declines"
    return f"{counted(len(drift.drops), 'sudden drop')}, slow decline {drift.decline:.2f}"


def drift_rows(drift):
    if drift is None:
        return []
    return [
        f"| Identity over time, SFace | lowest {drift.lowest_similarity_to_start:.2f} against the start, {describe_changes(drift)} "
        f"| A drop of {DROP} within a few frames, or a decline of {DECLINE} over the clip, means the face drifts. "
        "Each angle is compared with how that angle first looks |"
    ]


def skin_rows(skin):
    if skin is None:
        return []
    areas = ", ".join(
        f"{area} {number_or_none(summary.combined, 2)} ({counted(summary.frames, 'frame')})"
        for area, summary in skin.ratios_by_area.items()
    )
    left_out = (
        f", {counted(skin.uneven_pairs, 'frame')} left out for a different face size" if skin.uneven_pairs else ""
    )
    return [
        f"| Skin texture against the source at the same moments | {areas}{left_out} "
        f"| Below {SMOOTH_SKIN} smoother than the source, may look waxy. Above {ROUGH_SKIN} more lines or noise |"
    ]


def as_paragraphs(lines):
    return [part for line in lines for part in (line, "")]


def skipped_skin_check(skin):
    if skin is None:
        return [NO_SOURCE]
    if skin.comparisons:
        return []
    return [UNEVEN_FACES if skin.uneven_pairs else NO_SOURCE_FACE]


def skipped_checks(identity, skin):
    return ([identity.skipped] if identity.skipped else []) + skipped_skin_check(skin)


def clip_report(clip_name, frame_count, scores, notes, identity, skin):
    too_few = ", too few to rely on" if scores.front_frames and not scores.has_enough_front_views else ""
    front = f"{number_or_none(scores.front_similarity, 2)} ({counted(scores.front_frames, 'frame')}{too_few})"
    other = f"{number_or_none(scores.same_angle_similarity, 2)} ({counted(scores.other_angles, 'frame')})"
    all_clear = "**The numbers show no obvious problem. Age still has to be judged by eye.**"
    return [
        f"# Face check, {NAME}: {clip_name}",
        "",
        *list_notes(notes, "point", all_clear),
        "",
        "Contact sheet: [sheet.jpg](sheet.jpg). Zoom in on the frames in red and the ones with speech.",
        "",
        "| Item | Result | How to read it |",
        "| --- | --- | --- |",
        f"| Faces found | {scores.faces} of {frame_count} frames | {scores.speaking_frames} of them speaking |",
        *identity_rows(identity),
        f"| Front views against the portrait | {front} | {THRESHOLDS} |",
        f"| Side views and lowered heads against the same angle in the approved film | {other} "
        "| Only catches a change of style, cannot tell similar people apart |",
        f"| Cheek lines while speaking | {number_or_none(scores.cheek_lines, 1)} "
        f"| Above {DEEP_LINES} watch for nasolabial folds. Light affects it, so treat it as a hint |",
        *skin_rows(skin),
        "",
        *as_paragraphs(skipped_checks(identity, skin)),
        QUESTIONS,
    ]


def describe_image(face):
    identity = number_or_none(face.identity_similarity, 2)
    return f"| {face.seconds} | {face.path.name} | {face.similarity:.2f} | {identity} | {judge_image(face)} |"


def image_report(faces, notes, identity):
    all_clear = "**By the numbers all of them match the portrait. Age still has to be judged by eye.**"
    return [
        f"# Face check, {NAME}: images",
        "",
        *list_notes(notes, "image", all_clear),
        "",
        f"Contact sheet: [sheet.jpg](sheet.jpg). {THRESHOLDS}.",
        "",
        "| No. | File | Similarity to the portrait | Identity, SFace | Verdict |",
        "| --- | --- | --- | --- | --- |",
        *map(describe_image, faces),
        "",
        *as_paragraphs([identity.skipped] if identity.skipped else []),
        QUESTIONS,
    ]
