import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path

from shared.errors import Stop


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


def read_picture_stream(description):
    lines = [line for line in description.splitlines() if "Stream #" in line and "Video:" in line]
    lines = [line for line in lines if "attached pic" not in line]
    if not lines:
        return None
    size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", lines[0])
    frame_rate = re.search(r"([\d.]+) fps", lines[0])
    pixel_format = re.search(r"(yuv\w+|rgb\w+|gbr\w*)", lines[0])
    return {
        "codec": re.search(r"Video: (\w+)", lines[0])[1],
        "size": [int(size[1]), int(size[2])],
        "fps": float(frame_rate[1]) if frame_rate else None,
        "pix": pixel_format[0] if pixel_format else "?",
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


def count_decoded_frames(path):
    """Lets FFmpeg decode the whole picture stream."""
    decode = ("-map", "0:v:0", "-fps_mode", "passthrough", "-f", "null", "-")
    return last_frame_number(call_ffmpeg("-i", path, *decode).stderr)


def decodes_without_errors(path):
    """Lets FFmpeg decode every stream and stop at the first error."""
    process = call_ffmpeg("-v", "error", "-xerror", "-i", path, "-f", "null", "-")
    return process.returncode == 0 and not process.stderr
