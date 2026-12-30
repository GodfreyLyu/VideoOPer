import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

from face_check.angle_bank import load_bank, make_bank, parse_bank_ranges
from face_check.contact_sheet import write_contact_sheet
from face_check.face_finder import extract_frames, find_faces
from face_check.frame_choice import choose_frames, choose_images
from face_check.likeness import score_likeness
from face_check.report import clip_report, image_report
from face_check.verdicts import judge_clip, judge_images, summarize_faces
from shared.errors import Stop
from shared.files import sha256_of, unused_path, write_and_print_report, write_json
from shared.project_config import CONFIG, CONFIG_NAME, PROJECT_FOLDER, path_in_project
from shared.wording import counted

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp")
FEWEST_FACES_IN_CLIP = 3


@dataclass
class FaceCheck:
    inputs: list
    are_images: bool
    interval: tuple
    frame_count: int
    faces: list


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compare the lead's face with the reference portraits")
    parser.add_argument("clip", nargs="+", help="one video, or one or more images")
    parser.add_argument("--from", dest="start", type=float, help="start in the clip (seconds)")
    parser.add_argument("--to", dest="end", type=float, help="end in the clip (seconds)")
    parser.add_argument("--out", help="output folder")
    parser.add_argument(
        "--make-bank",
        metavar="FROM,TO,COUNT;...",
        type=parse_bank_ranges,
        help="build the angle bank from an approved film",
    )
    return parser.parse_args()


def is_image(path):
    return path.suffix.lower() in IMAGE_TYPES


def check_inputs(paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise Stop(f"cannot find the file {missing[0]}")
    if len(paths) > 1 and not all(is_image(path) for path in paths):
        raise Stop("only one video at a time, though several images are fine")


def reference_portraits():
    portraits = [PROJECT_FOLDER / path for path in CONFIG["face"]["refs"]]
    if not portraits:
        raise Stop(f"first add at least one reference portrait to face.refs in {CONFIG_NAME}")
    missing = [path_in_project(path) for path in portraits if not path.is_file()]
    if missing:
        raise Stop("cannot find the reference portrait " + ", ".join(missing))
    return portraits


def find_reference_faces(portraits):
    faces = find_faces(portraits)
    if len(faces) != len(portraits):
        raise Stop("no face found in one of the reference portraits, use a picture with a clear face")
    return faces


def check_number_of_faces(faces, frame_count, are_images):
    if len(faces) < (1 if are_images else FEWEST_FACES_IN_CLIP):
        raise Stop(
            f"only {counted(len(faces), 'face')} found in {counted(frame_count, 'image' if are_images else 'frame')}, "
            "not enough to check. Clips without a visible face do not need this tool"
        )


def find_faces_in_images(paths):
    faces = find_faces(paths, range(1, len(paths) + 1))
    check_number_of_faces(faces, len(paths), are_images=True)
    return FaceCheck(paths, True, (None, None), len(paths), faces)


def find_faces_in_clip(path, start, end, folder):
    files, times, interval = extract_frames(path, folder, start, end)
    faces = find_faces(files, times)
    check_number_of_faces(faces, len(files), are_images=False)
    return FaceCheck([path], False, interval, len(files), faces)


def rounded(value, digits):
    return None if value is None else round(float(value), digits)


def describe_face(face):
    return {
        "t": round(float(face.seconds), 3),
        "front": face.is_front_view,
        "sim": round(face.similarity, 3),
        "same": rounded(face.same_angle_similarity, 3),
        "open": round(float(face.mouth_opening), 3),
        "turn": round(float(face.turn), 3),
        "down": round(float(face.down), 3),
        "mark": rounded(face.cheek_lines, 1),
    }


def describe_check(check, scores, notes, chosen):
    names = [path_in_project(path) for path in check.inputs]
    checksums = [sha256_of(path) for path in check.inputs]
    return {
        "clip": names if check.are_images else names[0],
        "clip_sha256": checksums if check.are_images else checksums[0],
        "interval_s": list(check.interval),
        "frames": check.frame_count,
        "faces": scores.faces,
        "front_frames": scores.front_frames,
        "front_similarity": rounded(scores.front_similarity, 3),
        "same_angle_similarity": rounded(scores.same_angle_similarity, 3),
        "speaking_frames": scores.speaking_frames,
        "speaking_cheek_mark": rounded(scores.cheek_lines, 1),
        "notes": notes,
        "sheet": [{"t": round(float(face.seconds), 2), "why": sorted(reasons)} for face, reasons in chosen],
        "per_frame": [describe_face(face) for face in check.faces],
    }


def score_and_report(check, portraits, out):
    references = find_reference_faces(portraits)
    score_likeness(check.faces, references, load_bank())
    chosen = choose_images(check.faces) if check.are_images else choose_frames(check.faces)
    scores = summarize_faces(check.faces)
    name = check.inputs[0].name
    if check.are_images:
        notes = judge_images(check.faces)
        lines = image_report(check.faces, notes)
    else:
        notes = judge_clip(scores)
        lines = clip_report(name, check.frame_count, scores, notes)
    out.mkdir(parents=True)
    write_contact_sheet(out / "sheet.jpg", chosen, references[0], check.inputs[0].stem, check.are_images)
    write_json(out / "face.json", describe_check(check, scores, notes, chosen))
    write_and_print_report(out, lines)


def output_folder(options, path):
    default = path.parent.parent / "review" / f"FACE_{path.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def run():
    options = parse_arguments()
    paths = [Path(name).resolve() for name in options.clip]
    check_inputs(paths)
    if options.make_bank:
        make_bank(paths[0], options.make_bank)
        return
    portraits = reference_portraits()
    out = output_folder(options, paths[0])
    with tempfile.TemporaryDirectory(prefix="check_face_") as folder:
        if is_image(paths[0]):
            check = find_faces_in_images(paths)
        else:
            check = find_faces_in_clip(paths[0], options.start, options.end, folder)
        score_and_report(check, portraits, out)
    print("Folder: " + path_in_project(out))
