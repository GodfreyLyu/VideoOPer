import struct
import tempfile
from pathlib import Path

from shared.errors import Stop
from shared.ffmpeg import run_ffmpeg
from shared.video_colors import to_rgb


def picture_pattern(folder):
    return str(folder).replace("%", "%%") + "/%06d.png"


def extract_frames(video_path, video, frames, folder):
    """Lets FFmpeg write the frames it delivers, none repeated or dropped, as PNG files named by frame number."""
    filters = f"select=between(n\\,{frames[0]}\\,{frames[-1]}),{to_rgb(video)}"
    output = ("-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough", "-frames:v", len(frames))
    run_ffmpeg("-i", video_path, *output, "-start_number", frames[0], picture_pattern(folder))


def png_size(path):
    with open(path, "rb") as file:
        return struct.unpack(">II", file.read(24)[16:])


def require_all_pictures(folder, frames):
    written = len(list(folder.glob("*.png")))
    if written != len(frames):
        raise Stop(f"FFmpeg wrote {written} of {len(frames)} pictures")


def write_pictures(video_path, video, frames, folder):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".unfinished_", dir=folder.parent) as temporary:
        unfinished = Path(temporary) / "pictures"
        unfinished.mkdir()
        extract_frames(video_path, video, frames, unfinished)
        require_all_pictures(unfinished, frames)
        size = png_size(unfinished / f"{frames[0]:06d}.png")
        unfinished.replace(folder)
    return size
