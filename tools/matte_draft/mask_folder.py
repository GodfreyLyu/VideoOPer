import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2

from shared.errors import Stop


def mask_path(folder, number):
    return folder / f"{number:06d}.png"


def write_mask(folder, number, mask):
    if not cv2.imwrite(str(mask_path(folder, number)), mask):
        raise Stop(f"cannot write the mask of frame {number}. Is the disk full?")


@contextmanager
def folder_that_appears_complete(folder):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".unfinished_", dir=folder.parent) as temporary:
        unfinished = Path(temporary) / "masks"
        unfinished.mkdir()
        yield unfinished
        unfinished.replace(folder)
