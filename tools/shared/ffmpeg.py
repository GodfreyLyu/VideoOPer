import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path

from shared.errors import Stop

PICTURE_FORMAT = (
    r", (?P<pix>[a-z]\w*)(?:\((?P<details>(?:[^()]|\([^()]*\))*)\))?, (?P<width>\d{2,5})x(?P<height>\d{2,5})"
)
COLOR_RANGES = ("tv", "pc")
FIELD_ORDERS = ("progressive", "top", "bottom")
UNKNOWN_COLORS = ("unknown", "reserved", "unspecified")
NO_TIME = -(2**63)


@cache
def ffmpeg_program():
    if os.environ.get("FF"):
        return os.environ["FF"]
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg") or "ffmpeg"


def call_ffmpeg(*arguments):
    """Runs FFmpeg and returns the finished process, also when FFmpeg reports an error."""
    command = [ffmpeg_program(), "-hide_banner", "-nostdin", *map(str, arguments)]
    try:
        return subprocess.run(command, capture_output=True)
    except FileNotFoundError as error:
        raise Stop("cannot find FFmpeg. Install imageio-ffmpeg or set the FF variable") from error


def run_ffmpeg(*arguments):
    """Runs FFmpeg, stops when it fails and returns what it wrote to standard output."""
    process = call_ffmpeg("-v", "error", *arguments)
    if process.returncode:
        raise Stop("FFmpeg failed: " + process.stderr.decode(errors="replace")[-600:])
    return process.stdout


def read_duration(description):
    found = re.search(r"Duration: (\d+):(\d+):([\d.]+)", description)
    return int(found[1]) * 3600 + int(found[2]) * 60 + float(found[3]) if found else None


def read_color_names(text):
    names = [None if name in UNKNOWN_COLORS else name for name in text.split("/")]
    matrix, primaries, transfer = names if len(names) == 3 else names * 3
    return {"matrix": matrix, "primaries": primaries, "transfer": transfer}


def is_color_names(item):
    return item not in COLOR_RANGES and item.split(" ")[0] not in FIELD_ORDERS


def read_color_tags(details):
    items = [item.strip() for item in details.split(",")] if details else []
    color_range = next((item for item in items if item in COLOR_RANGES), None)
    names = next((item for item in items if is_color_names(item)), "unknown")
    return {"range": color_range, **read_color_names(names)}


def read_picture_stream(description):
    lines = [line for line in description.splitlines() if "Stream #" in line and "Video:" in line]
    lines = [line for line in lines if "attached pic" not in line]
    if not lines:
        return None
    picture = re.search(PICTURE_FORMAT, lines[0])
    if not picture:
        raise Stop("cannot read the picture format from: " + lines[0].strip())
    frame_rate = re.search(r"([\d.]+) fps", lines[0])
    return {
        "codec": re.search(r"Video: (\w+)", lines[0])[1],
        "size": [int(picture["width"]), int(picture["height"])],
        "fps": float(frame_rate[1]) if frame_rate else None,
        "pix": picture["pix"],
        "colors": read_color_tags(picture["details"]),
    }


def probe_media(path):
    """Asks FFmpeg for the duration, the picture stream and the number of sound streams."""
    if not Path(path).is_file():
        raise Stop(f"cannot find the file {path}")
    description = call_ffmpeg("-i", path).stderr.decode(errors="replace")
    return {
        "duration": read_duration(description),
        "sound_streams": len(re.findall(r"Stream #.*Audio:", description)),
        "video": read_picture_stream(description),
    }


def last_frame_number(messages):
    numbers = re.findall(r"frame=\s*(\d+)", messages.decode())
    return int(numbers[-1]) if numbers else 0


def count_stored_frames(path):
    """Lets FFmpeg copy the picture stream without decoding it, which is fast."""
    copy = ("-map", "0:v:0", "-fps_mode", "passthrough", "-c", "copy", "-f", "null", "-")
    return last_frame_number(call_ffmpeg("-i", path, *copy).stderr)


def list_frame_times(path):
    """Lets FFmpeg list the time of every stored picture, in the order they are shown, without decoding."""
    listing = run_ffmpeg("-copyts", "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-").decode()
    numerator, denominator = map(int, re.search(r"#tb 0: (\d+)/(\d+)", listing).groups())
    times = [int(line.split(",")[2]) for line in listing.splitlines() if line and not line.startswith("#")]
    if NO_TIME in times:
        return [None] * len(times)
    return sorted(time * numerator / denominator for time in times)


def decode_and_count_frames(path):
    """Lets FFmpeg decode the picture and the sound once, count the pictures and stop at the first error."""
    streams = ("-map", "0:v:0", "-map", "0:a?", "-fps_mode", "passthrough")
    process = call_ffmpeg("-v", "error", "-xerror", "-i", path, *streams, "-progress", "pipe:1", "-f", "null", "-")
    frames = last_frame_number(process.stdout)
    return frames, process.returncode == 0 and not process.stderr
