import hashlib
import json
import os
import platform
from pathlib import Path

from shared.ffmpeg import ffmpeg_program, ffmpeg_version
from shared.project_config import TOOLS_FOLDER
from vision.apple_vision import SOURCE
from vision.vision_pipe import VisionPipe

PEOPLE_CACHE = Path(os.environ.get("VIDEOOPER_PEOPLE_CACHE") or TOOLS_FOLDER / ".build" / "people_cache")


def cache_file(description):
    system = [platform.mac_ver()[0], ffmpeg_program(), ffmpeg_version()]
    text = "\n".join([description, SOURCE.read_text(encoding="utf-8"), *system])
    return PEOPLE_CACHE / f"{hashlib.sha256(text.encode()).hexdigest()}.json"


def save_in_cache(file, people):
    file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_suffix(f".{os.getpid()}")
    unfinished.write_text(json.dumps(people), encoding="utf-8")
    os.replace(unfinished, file)


class PeopleLocator:
    def __init__(self, size, description):
        self.file = cache_file(description)
        self.pipe = None if self.file.is_file() else VisionPipe("people", size)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.pipe:
            self.pipe.__exit__(*error)

    def send(self, frame):
        if self.pipe:
            self.pipe.send(frame)

    def people(self):
        if not self.pipe:
            return json.loads(self.file.read_text(encoding="utf-8"))
        people = self.pipe.descriptions()
        save_in_cache(self.file, people)
        return people
