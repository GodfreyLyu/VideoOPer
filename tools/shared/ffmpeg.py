import os
import re
import shutil
import subprocess
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import NamedTuple

from shared.errors import Stop

PICTURE_SIZE = r", (\d{2,5})x(\d{2,5})"
PIXEL_FORMAT_AT_THE_END = r", ([a-z]\w*)(?:\((.*)\))?$"
COLOR_RANGES = ("tv", "pc")
FIELD_ORDERS = ("progressive", "top", "bottom")
UNKNOWN_COLORS = ("unknown", "reserved", "unspecified")


class FrameTicks(NamedTuple):
    time_base: Fraction
    times: list
    durations: list
    size: tuple = None

    def shown_for(self, frame):
        if frame + 1 == len(self.times):
            return self.durations[frame]
        time, following = self.times[frame : frame + 2]
        return None if time is None or following is None else following - time


@cache
def ffmpeg_program():
    if os.environ.get("FF"):
        return os.environ["FF"]
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg") or "ffmpeg"


@cache
def ffmpeg_version():
    """Asks FFmpeg for the first line of its version, which names the release."""
    output = call_ffmpeg("-version").stdout.decode(errors="replace")
    return output.splitlines()[0] if output else ""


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


def names_color_space(item):
    return item not in COLOR_RANGES and item.split(" ")[0] not in FIELD_ORDERS


def read_color_tags(details):
    items = [item.strip() for item in details.split(",")] if details else []
    color_range = next((item for item in items if item in COLOR_RANGES), None)
    names = next((item for item in items if names_color_space(item)), "unknown")
    return {"range": color_range, **read_color_names(names)}


def read_size_and_pixel_format(line):
    size = re.search(PICTURE_SIZE, line)
    pixel_format = size and re.search(PIXEL_FORMAT_AT_THE_END, line[: size.start()])
    if not pixel_format:
        raise Stop("cannot read the picture format from: " + line.strip())
    return [int(size[1]), int(size[2])], pixel_format[1], pixel_format[2]


def read_picture_stream(description):
    lines = [line for line in description.splitlines() if "Stream #" in line and "Video:" in line]
    lines = [line for line in lines if "attached pic" not in line]
    if not lines:
        return None
    size, pixel_format, details = read_size_and_pixel_format(lines[0])
    frame_rate = re.search(r"([\d.]+) fps", lines[0])
    sample_shapes = re.findall(r"SAR (\d+:\d+)", lines[0])
    return {
        "codec": re.search(r"Video: (\w+)", lines[0])[1],
        "size": size,
        "fps": float(frame_rate[1]) if frame_rate else None,
        "pix": pixel_format,
        "sar": sample_shapes[-1] if sample_shapes else None,
        "colors": read_color_tags(details),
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


def read_frame_time(time, time_base):
    return None if time is None else time * time_base


def file_version(path):
    details = Path(path).stat()
    return str(Path(path).resolve()), details.st_mtime_ns, details.st_size


def list_frame_times(path):
    return list(frame_times_of_version(file_version(path)))


@cache
def frame_times_of_version(version):
    return tuple(decode_frame_times(version[0]))


def read_ticks(text):
    return None if text == "NOPTS" else int(text)


def read_frame_durations(messages, frame_count):
    durations = [read_ticks(text) or None for text in re.findall(r" duration:\s*(\S+) duration_time", messages)]
    return durations if len(durations) == frame_count else [None] * frame_count


def read_delivered_size(messages):
    found = re.search(r" s:(\d+)x(\d+) ", messages)
    return (int(found[1]), int(found[2])) if found else None


def read_frame_ticks(path):
    """Lets FFmpeg decode the picture and report the time of every frame it delivers, in that order."""
    report = ("-map", "0:v:0", "-fps_mode", "passthrough", "-vf", "showinfo=checksum=0", "-f", "null", "-")
    process = call_ffmpeg("-copyts", "-i", path, *report)
    messages = process.stderr.decode(errors="replace")
    time_base = re.search(r"config in time_base: (\d+/\d+)", messages)
    if process.returncode or not time_base:
        raise Stop("FFmpeg failed: " + messages[-600:])
    times = [read_ticks(text) for text in re.findall(r" pts:\s*(\S+)", messages)]
    durations = read_frame_durations(messages, len(times))
    return FrameTicks(Fraction(time_base[1]), times, durations, read_delivered_size(messages))


@cache
def ticks_of_version(version):
    return read_frame_ticks(version[0])


def delivered_picture_size(path):
    """Asks FFmpeg for the size of the pictures it delivers, turned as the rotation flag of a phone video says."""
    return ticks_of_version(file_version(path)).size


def has_rotation_flag(path):
    """Asks FFmpeg for the file and its first frame as stored and looks for a flag that turns or mirrors the picture."""
    first_frame = ("-map", "0:v:0", "-frames:v", 1, "-vf", "showinfo=checksum=0", "-f", "null", "-")
    description = call_ffmpeg("-noautorotate", "-i", path, *first_frame).stderr.decode(errors="replace")
    return bool(re.search(r"display ?matrix: rotation of", description, re.IGNORECASE))


def decode_frame_times(path):
    ticks = ticks_of_version(file_version(path))
    return [read_frame_time(time, float(ticks.time_base)) for time in ticks.times]


def decode_and_count_frames(path, with_sound=True):
    """Lets FFmpeg decode the picture and, if wanted, the sound once, count the pictures and stop at the first error."""
    sound = ("-map", "0:a?") if with_sound else ()
    streams = ("-map", "0:v:0", *sound, "-fps_mode", "passthrough", "-enc_time_base:v", "demux")
    process = call_ffmpeg("-v", "error", "-xerror", "-i", path, *streams, "-progress", "pipe:1", "-f", "null", "-")
    frames = last_frame_number(process.stdout)
    return frames, process.returncode == 0 and not process.stderr
