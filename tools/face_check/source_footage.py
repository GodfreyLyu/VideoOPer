from dataclasses import dataclass
from pathlib import Path

import numpy as np

from face_check.face_finder import extract_frames, find_faces
from shared.errors import Stop
from shared.ffmpeg import probe_media

MOST_LENGTH_DIFFERENCE = 1
MOST_SKIN_FRAMES = 24


@dataclass
class SourceFootage:
    path: Path
    interval: tuple
    clip_duration: float

    def source_seconds_at(self, clip_seconds):
        start, end = self.interval
        return start + clip_seconds * (end - start) / self.clip_duration


def choose_source_interval(start, end, source_duration, clip_duration):
    is_guess = start is None or end is None
    start, end = start or 0, end or source_duration
    if not 0 <= start < end <= source_duration + 0.1:
        raise Stop(f"the source is only {source_duration} s long, so {start} to {end} is not valid")
    if is_guess and abs(end - start - clip_duration) > MOST_LENGTH_DIFFERENCE:
        raise Stop(
            f"the source is {end - start:.2f} s and the clip {clip_duration:.2f} s, too far apart. "
            "Give the range with --source-from and --source-to"
        )
    return start, end


def open_source_footage(path, start, end, clip):
    if not path.is_file():
        raise Stop(f"cannot find the source {path}")
    clip_duration = probe_media(clip)["duration"]
    interval = choose_source_interval(start, end, probe_media(path)["duration"], clip_duration)
    return SourceFootage(path, interval, clip_duration)


def spread_out(faces, count):
    return [faces[i] for i in sorted(set(np.linspace(0, len(faces) - 1, count).round().astype(int)))]


def extract_source_frames(source, clip_interval, folder):
    start, end = map(source.source_seconds_at, clip_interval)
    files, times, _ = extract_frames(source.path, Path(folder) / "source", start, end)
    if not files:
        raise Stop(f"no frames could be read from the source between {start:.2f} and {end:.2f} s")
    return files, times


def pair_with_source_faces(faces, source, clip_interval, folder):
    files, times = extract_source_frames(source, clip_interval, folder)
    chosen = spread_out(faces, MOST_SKIN_FRAMES)
    nearest = [int(np.abs(times - source.source_seconds_at(face.seconds)).argmin()) for face in chosen]
    numbers = sorted(set(nearest))
    found = {face.path: face for face in find_faces([files[i] for i in numbers], times[numbers])}
    return [(face, found[files[i]]) for face, i in zip(chosen, nearest, strict=True) if files[i] in found]
