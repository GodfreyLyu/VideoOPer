import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from face_check.face_finder import extract_frames, find_faces
from shared.errors import Stop
from shared.files import sha256_of, write_json
from shared.project_config import CONFIG, CONFIG_NAME, PROJECT_FOLDER, path_in_project
from shared.wording import counted


def parse_bank_ranges(text):
    ranges = [part.split(",") for part in text.split(";")]
    return [(float(start), float(end), int(count)) for start, end, count in ranges]


def bank_folder():
    return PROJECT_FOLDER / CONFIG["face"]["bank"] if CONFIG["face"]["bank"] else None


def load_bank():
    folder = bank_folder()
    return find_faces(sorted(folder.glob("*.jpg"))) if folder and folder.exists() else []


def pick_different_angles(faces, count):
    poses = np.stack([face.pose for face in faces])
    most_usual = int(((poses - np.median(poses, 0)) ** 2).sum(1).argmin())
    picked = [most_usual]
    while len(picked) < min(count, len(faces)):
        distance_to_picked = np.min([((poses - poses[i]) ** 2).sum(1) for i in picked], 0)
        picked.append(int(distance_to_picked.argmax()))
    return [faces[i] for i in sorted(picked)]


def collect_faces(film, ranges, folder):
    collected = []
    for number, (start, end, count) in enumerate(ranges):
        files, times, _ = extract_frames(film, Path(folder) / str(number), start, end)
        complete = [face for face in find_faces(files, times) if face.box[0] > 0 and face.box[1] > 0]
        if not complete:
            raise Stop(f"no complete face found from {start} to {end} s")
        collected += pick_different_angles(complete, count)
    return collected


def save_face_with_surroundings(face, file):
    picture = Image.open(face.path).convert("RGB")
    x, y, width, height = face.box
    center_x, center_y = x + width / 2, y + height / 2
    box = (
        max(0, round(center_x - width)),
        max(0, round(center_y - width)),
        min(picture.width, round(center_x + width)),
        min(picture.height, round(center_y + width)),
    )
    picture.crop(box).save(file, quality=94)


def make_bank(film, ranges):
    folder = bank_folder()
    if not folder:
        raise Stop(f"first set face.bank in {CONFIG_NAME} to the folder for the angle bank")
    if folder.exists():
        raise Stop(f"{path_in_project(folder)} already exists and will not be overwritten")
    with tempfile.TemporaryDirectory(prefix="check_face_") as temporary:
        faces = collect_faces(film, ranges, temporary)
        folder.mkdir(parents=True)
        names = [f"{number:02d}.jpg" for number in range(1, len(faces) + 1)]
        for face, name in zip(faces, names, strict=True):
            save_face_with_surroundings(face, folder / name)
    write_json(
        folder / "index.json",
        {
            "source": path_in_project(film),
            "source_sha256": sha256_of(film),
            "note": f"{CONFIG['face']['name']} in an approved film, picked by angle, for comparison only",
            "faces": [
                {"file": name, "film_s": round(float(face.seconds), 2)} for face, name in zip(faces, names, strict=True)
            ],
        },
    )
    print(f"{counted(len(faces), 'face')} saved to {path_in_project(folder)}")
