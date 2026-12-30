from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shared.ffmpeg import ffmpeg_program, probe_media, run_ffmpeg
from shared.files import sha256_of
from shared.video_colors import to_rgb
from shared.video_decoding import decode_pictures

CANVAS_WIDTH, CANVAS_HEIGHT = 720, 1280
CANVAS_SIZE = (CANVAS_WIDTH, CANVAS_HEIGHT)
QUARTER_CANVAS_SIZE = (CANVAS_WIDTH // 4, CANVAS_HEIGHT // 4)


def onto_canvas(video):
    fit = to_rgb(video, f"w={CANVAS_WIDTH}", f"h={CANVAS_HEIGHT}", "force_original_aspect_ratio=decrease", "flags=area")
    return f"{fit},pad={CANVAS_WIDTH}:{CANVAS_HEIGHT}:(ow-iw)/2:(oh-ih)/2"


def select_frames(frames):
    return "select=" + "+".join(f"eq(n\\,{frame})" for frame in frames)


@dataclass
class CanvasVideo:
    path: Path
    canvas: str
    resample: tuple
    input_options: tuple
    output_options: tuple

    def decode(self, selection=()):
        filters = [*self.resample, *selection, self.canvas]
        return decode_pictures(self.path, CANVAS_SIZE, filters, self.input_options, self.output_options)

    def pictures(self):
        return self.decode()

    def pictures_of_frames(self, frames):
        frames = sorted(frames)
        return dict(zip(frames, self.decode([select_frames(frames)]), strict=True))

    def description(self):
        settings = [self.canvas, *self.resample, *self.input_options, *self.output_options, ffmpeg_program()]
        return " ".join([sha256_of(self.path), *map(str, settings)])


def open_on_canvas(path, start=None, seconds=None, frame_rate=None):
    video = probe_media(path)["video"]
    seek = ("-ss", start) if start else ()
    length = ("-t", seconds) if seconds else ()
    resample = (f"fps={frame_rate}",) if frame_rate else ()
    return CanvasVideo(Path(path), onto_canvas(video), resample, seek, length)


def read_canvas_picture(path, seconds=None):
    """Lets FFmpeg decode one picture onto the canvas as RGB, or returns None when there is no picture."""
    seek = () if seconds is None else ("-ss", seconds)
    filters = onto_canvas(probe_media(path)["video"])
    pixels = run_ffmpeg(*seek, "-i", path, "-frames:v", 1, "-vf", filters, "-f", "rawvideo", "-")
    if len(pixels) != CANVAS_WIDTH * CANVAS_HEIGHT * 3:
        return None
    return np.frombuffer(pixels, np.uint8).reshape(CANVAS_HEIGHT, CANVAS_WIDTH, 3)
