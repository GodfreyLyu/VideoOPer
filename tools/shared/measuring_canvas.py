import numpy as np

from shared.ffmpeg import probe_media, run_ffmpeg
from shared.video_colors import to_rgb
from shared.video_decoding import decode_all_pictures

CANVAS_WIDTH, CANVAS_HEIGHT = 720, 1280
CANVAS_SIZE = (CANVAS_WIDTH, CANVAS_HEIGHT)
QUARTER_CANVAS_SIZE = (CANVAS_WIDTH // 4, CANVAS_HEIGHT // 4)


def onto_canvas(video):
    fit = to_rgb(video, f"w={CANVAS_WIDTH}", f"h={CANVAS_HEIGHT}", "force_original_aspect_ratio=decrease", "flags=area")
    return f"{fit},pad={CANVAS_WIDTH}:{CANVAS_HEIGHT}:(ow-iw)/2:(oh-ih)/2"


def read_canvas_frames(path, start=None, seconds=None, frame_rate=None):
    video = probe_media(path)["video"]
    seek = ("-ss", start) if start else ()
    length = ("-t", seconds) if seconds else ()
    resample = f"fps={frame_rate}," if frame_rate else ""
    return decode_all_pictures(path, CANVAS_SIZE, resample + onto_canvas(video), seek, length)


def read_canvas_picture(path, seconds=None):
    """Lets FFmpeg decode one picture onto the canvas as RGB, or returns None when there is no picture."""
    seek = () if seconds is None else ("-ss", seconds)
    filters = onto_canvas(probe_media(path)["video"])
    pixels = run_ffmpeg(*seek, "-i", path, "-frames:v", 1, "-vf", filters, "-f", "rawvideo", "-")
    if len(pixels) != CANVAS_WIDTH * CANVAS_HEIGHT * 3:
        return None
    return np.frombuffer(pixels, np.uint8).reshape(CANVAS_HEIGHT, CANVAS_WIDTH, 3)
