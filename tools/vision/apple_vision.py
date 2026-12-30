import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from functools import cache
from pathlib import Path

import numpy as np

from shared.errors import Stop
from shared.project_config import TOOLS_FOLDER

SOURCE = Path(__file__).with_name("apple_vision.swift")
PROGRAM = TOOLS_FOLDER / ".build" / "apple_vision"
PEOPLE_CACHE = TOOLS_FOLDER / ".build" / "people_cache"


def is_up_to_date(program):
    return program.exists() and program.stat().st_mtime >= SOURCE.stat().st_mtime


def compile_program():
    """Compiles apple_vision.swift with swiftc from the Xcode command line tools."""
    PROGRAM.parent.mkdir(exist_ok=True)
    unfinished = PROGRAM.with_suffix(f".{os.getpid()}")
    process = subprocess.run(["swiftc", "-O", str(SOURCE), "-o", str(unfinished)], capture_output=True, text=True)
    if process.returncode:
        raise Stop(f"{SOURCE.name} did not compile: {process.stderr[-400:]}")
    os.replace(unfinished, PROGRAM)


def vision_is_available():
    return sys.platform == "darwin" and bool(shutil.which("swiftc"))


@cache
def vision_program():
    if not vision_is_available():
        raise Stop(
            "hands, faces and bodies are located with Apple's Vision framework, which needs macOS "
            "and the Xcode command line tools (xcode-select --install)"
        )
    if not is_up_to_date(PROGRAM):
        compile_program()
    return str(PROGRAM)


def read_descriptions(output, count):
    lines = output.decode().splitlines()
    if len(lines) != count:
        raise Stop("the locator returned the wrong number of lines")
    return [json.loads(line) for line in lines]


def describe_images(what, images):
    """Runs Apple Vision once over all images and returns one description per image."""
    command = [vision_program(), what, *map(str, images)]
    return read_descriptions(subprocess.run(command, capture_output=True).stdout, len(images))


def raw_bytes(frames):
    return memoryview(np.ascontiguousarray(frames)).cast("B")


def send_frames(pipe, frames):
    with contextlib.suppress(BrokenPipeError), pipe:
        pipe.write(raw_bytes(frames))


def describe_frames(what, frames):
    """Sends raw RGB frames to Apple Vision through a pipe and returns one description per frame."""
    count, height, width = frames.shape[:3]
    command = [vision_program(), what, "--raw", f"{width}x{height}"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sender = threading.Thread(target=send_frames, args=(process.stdin, frames))
    sender.start()
    with process.stdout as output:
        descriptions = output.read()
    sender.join()
    process.wait()
    return read_descriptions(descriptions, count)


def people_cache_file(frames):
    digest = hashlib.sha256(SOURCE.read_bytes())
    digest.update(str(frames.shape).encode())
    digest.update(raw_bytes(frames))
    return PEOPLE_CACHE / f"{digest.hexdigest()}.json"


def save_in_cache(file, people):
    file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_suffix(f".{os.getpid()}")
    unfinished.write_text(json.dumps(people), encoding="utf-8")
    os.replace(unfinished, file)


def locate_people_in_frames(frames):
    file = people_cache_file(frames)
    if file.is_file():
        return json.loads(file.read_text(encoding="utf-8"))
    people = describe_frames("people", frames)
    save_in_cache(file, people)
    return people


def locate_people(images):
    return describe_images("people", images)


def find_face_landmarks(images):
    return describe_images("face-landmarks", images)


def compute_image_features(images):
    return [description["features"] for description in describe_images("image-features", images)]
