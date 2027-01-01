import json
import os
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

from shared.errors import Stop
from shared.project_config import TOOLS_FOLDER

SOURCE = Path(__file__).with_name("apple_vision.swift")
BUILD_FOLDER = TOOLS_FOLDER / ".build"


def is_up_to_date(program, source):
    return program.exists() and program.stat().st_mtime >= source.stat().st_mtime


def compile_program(source, program):
    """Compiles a Swift file with swiftc from the Xcode command line tools."""
    program.parent.mkdir(exist_ok=True)
    unfinished = program.with_suffix(f".{os.getpid()}")
    process = subprocess.run(["swiftc", "-O", str(source), "-o", str(unfinished)], capture_output=True, text=True)
    if process.returncode:
        raise Stop(f"{source.name} did not compile: {process.stderr[-400:]}")
    os.replace(unfinished, program)


def vision_is_available():
    return sys.platform == "darwin" and bool(shutil.which("swiftc"))


@cache
def vision_program(source):
    if not vision_is_available():
        raise Stop(
            "hands, faces, bodies and the foreground are found with Apple's Vision framework, which needs macOS "
            "and the Xcode command line tools (xcode-select --install)"
        )
    program = BUILD_FOLDER / source.stem
    if not is_up_to_date(program, source):
        compile_program(source, program)
    return str(program)


def read_descriptions(output, count):
    lines = output.decode().splitlines()
    if len(lines) != count:
        raise Stop("the locator returned the wrong number of lines")
    return [json.loads(line) for line in lines]


def describe_images(what, images):
    """Runs Apple Vision once over all images and returns one description per image."""
    command = [vision_program(SOURCE), what, *map(str, images)]
    return read_descriptions(subprocess.run(command, capture_output=True).stdout, len(images))


def locate_people(images):
    return describe_images("people", images)


def find_face_landmarks(images):
    return describe_images("face-landmarks", images)


def compute_image_features(images):
    return [description["features"] for description in describe_images("image-features", images)]
