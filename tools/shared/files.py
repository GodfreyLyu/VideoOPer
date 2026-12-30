import hashlib
import json
from pathlib import Path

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


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=1)


def write_json(path, data):
    Path(path).write_text(json_text(data), encoding="utf-8")


def write_and_print_report(folder, lines):
    text = "\n".join(lines) + "\n"
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
