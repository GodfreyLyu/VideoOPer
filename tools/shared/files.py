import hashlib
import json
from pathlib import Path

from shared.errors import Stop

READ_SIZE = 1 << 20


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(READ_SIZE):
            digest.update(block)
    return digest.hexdigest()


def unused_path(wanted):
    wanted = Path(wanted)
    path, number = wanted, 1
    while path.exists():
        number += 1
        path = wanted.with_name(f"{wanted.name}_{number:02d}")
    return path


def require_free_folder(folder):
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise Stop(f"{folder} exists and is not an empty folder. Give a new folder")


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=1)


def write_json(path, data):
    Path(path).write_text(json_text(data), encoding="utf-8")


def write_and_print_report(folder, lines):
    text = "\n".join(lines) + "\n"
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
