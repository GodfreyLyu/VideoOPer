from pathlib import Path

import numpy as np

from face_check.aligned_face import AlignedFace
from shared.errors import Stop
from shared.ffmpeg import probe_media, run_ffmpeg
from shared.video_colors import to_rgb
from vision.apple_vision import find_face_landmarks

MOST_FRAMES = 300
LEAST_CONFIDENCE = 0.4
SMALLEST_FACE = 40


def is_usable(landmarks):
    return bool(
        landmarks
        and landmarks["conf"] >= LEAST_CONFIDENCE
        and landmarks["lips"]
        and landmarks["contour"]
        and landmarks["nose"]
        and min(landmarks["box"][2:]) > SMALLEST_FACE
    )


def find_faces(files, times=None):
    times = [0] * len(files) if times is None else times
    found = zip(files, find_face_landmarks(files), times, strict=True)
    return [AlignedFace(file, landmarks, seconds) for file, landmarks, seconds in found if is_usable(landmarks)]


def choose_frame_rate(clip_frame_rate, seconds):
    return min(clip_frame_rate, 24 if clip_frame_rate <= 30 else 20, MOST_FRAMES / seconds)


def choose_interval(start, end, duration):
    start, end = start or 0, min(end or duration, duration)
    if not 0 <= start < end:
        raise Stop(f"{start} to {end} is not valid, the clip is {duration} s long")
    return start, end


def extract_frames(path, folder, start=None, end=None):
    """Lets FFmpeg write at most 300 frames as images and returns them with their times in the clip."""
    media = probe_media(path)
    if not media["video"]:
        raise Stop("the file has no picture")
    start, end = choose_interval(start, end, media["duration"])
    clip_frame_rate = media["video"]["fps"] or 24
    frame_rate = choose_frame_rate(clip_frame_rate, end - start)
    resample = f"fps={frame_rate:.6f}," if frame_rate < clip_frame_rate - 0.01 else ""
    filters = resample + to_rgb(media["video"])
    folder = Path(folder) / "frames"
    folder.mkdir(parents=True)
    stream = ("-map", "0:v:0", "-an", "-vf", filters, "-fps_mode", "passthrough", "-q:v", 2)
    run_ffmpeg("-ss", start, "-i", path, "-t", end - start, *stream, folder / "%05d.jpg")
    files = sorted(folder.glob("*.jpg"))
    return files, start + np.arange(len(files)) / frame_rate, (start, end)
