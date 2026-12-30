from face_check.verdicts import DEEP_LINES, LIKE, UNLIKE, judge_image
from shared.project_config import CONFIG
from shared.wording import counted

NAME = CONFIG["face"]["name"]
QUESTIONS = (
    f"For a person to decide: {CONFIG['face']['expect'] or 'does the age look right'}; are there extra wrinkles, "
    "creases by the mouth or hollow cheeks while speaking, turning or looking down; is it the same person."
)
THRESHOLDS = f"Below {LIKE} look closely, below {UNLIKE} it is probably another face"


def number_or_none(value, digits):
    return "none" if value is None else f"{value:.{digits}f}"


def list_notes(notes, noun, all_clear):
    if not notes:
        return [all_clear]
    return [f"**{counted(len(notes), noun)} to look at.**", "", *(f"- {note}" for note in notes)]


def clip_report(clip_name, frame_count, scores, notes):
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
        f"| Front views against the portrait | {front} | {THRESHOLDS} |",
        f"| Side views and lowered heads against the same angle in the approved film | {other} "
        "| Only catches a change of style, cannot tell similar people apart |",
        f"| Cheek lines while speaking | {number_or_none(scores.cheek_lines, 1)} "
        f"| Above {DEEP_LINES} watch for nasolabial folds. Light affects it, so treat it as a hint |",
        "",
        QUESTIONS,
    ]


def image_report(faces, notes):
    all_clear = "**By the numbers all of them match the portrait. Age still has to be judged by eye.**"
    rows = [f"| {face.seconds} | {face.path.name} | {face.similarity:.2f} | {judge_image(face)} |" for face in faces]
    return [
        f"# Face check, {NAME}: images",
        "",
        *list_notes(notes, "image", all_clear),
        "",
        f"Contact sheet: [sheet.jpg](sheet.jpg). {THRESHOLDS}.",
        "",
        "| No. | File | Similarity to the portrait | Verdict |",
        "| --- | --- | --- | --- |",
        *rows,
        "",
        QUESTIONS,
    ]
