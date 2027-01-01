import subprocess
import tempfile
from pathlib import Path

import numpy as np

from shared.errors import Stop
from vision.apple_vision import vision_program

SOURCE = Path(__file__).with_name("foreground_matte.swift")


def start_matting(size, messages):
    """Starts Apple Vision, which answers every raw RGB frame from a pipe with its raw gray matte."""
    command = [vision_program(SOURCE), *map(str, size)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=messages)


def stop_with_reason(process, messages):
    code = process.wait()
    messages.seek(0)
    reason = messages.read().decode(errors="replace")[-600:].strip()
    raise Stop("Apple Vision stopped before it had all frames: " + (reason or f"it ended with code {code}"))


def send_picture(process, picture):
    try:
        process.stdin.write(np.ascontiguousarray(picture))
        process.stdin.flush()
    except BrokenPipeError:
        pass


def close_input(process):
    try:
        process.stdin.close()
    except BrokenPipeError:
        pass


def find_foreground_mattes(pictures, size):
    width, height = size
    with tempfile.TemporaryFile() as messages:
        process = start_matting(size, messages)
        try:
            for picture in pictures:
                send_picture(process, picture)
                levels = process.stdout.read(width * height)
                if len(levels) < width * height:
                    stop_with_reason(process, messages)
                yield np.frombuffer(levels, np.uint8).reshape(height, width)
        finally:
            process.kill()
            close_input(process)
            process.stdout.close()
            process.wait()
