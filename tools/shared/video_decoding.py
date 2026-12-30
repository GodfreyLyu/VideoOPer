import subprocess
import tempfile
from contextlib import closing

import numpy as np

from shared.errors import Stop
from shared.ffmpeg import ffmpeg_program, file_version

PIPE_BUFFER = 10**7
SEEK_MARGIN = 1.5
FILES_WHERE_SEEKING_MISSED = set()


def start_decoder(path, filters, input_options, output_options, messages):
    """Starts FFmpeg, which writes the decoded pictures as raw RGB to a pipe."""
    command = [ffmpeg_program(), "-v", "error", "-nostdin", *map(str, input_options), "-i", str(path)]
    command += ["-map", "0:v:0", *map(str, output_options), "-fps_mode", "passthrough", "-vf", ",".join(filters)]
    command += ["-f", "rawvideo", "-"]
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=messages, bufsize=PIPE_BUFFER)


def stop_with_messages(path, messages):
    messages.seek(0)
    raise Stop(f"FFmpeg could not decode {path}: " + messages.read().decode(errors="replace")[-600:])


def read_pictures(decoder, width, height):
    picture_bytes = width * height * 3
    while len(pixels := decoder.stdout.read(picture_bytes)) == picture_bytes:
        yield np.frombuffer(pixels, np.uint8).reshape(height, width, 3)


def decode_pictures(path, size, filters, input_options=(), output_options=()):
    with tempfile.TemporaryFile() as messages:
        decoder = start_decoder(path, filters, input_options, output_options, messages)
        try:
            yield from read_pictures(decoder, *size)
            if decoder.wait():
                stop_with_messages(path, messages)
        finally:
            decoder.kill()
            decoder.stdout.close()
            decoder.wait()


def time_between_frames(frame_times, frame):
    return (frame_times[frame - 1] + frame_times[frame]) / 2


def time_after_frame(frame_times, frame):
    if frame + 1 < len(frame_times):
        return time_between_frames(frame_times, frame + 1)
    return 2 * frame_times[frame] - time_between_frames(frame_times, frame)


def can_seek_to(frame_times, frame):
    return frame > 0 and None not in frame_times[frame - 1 : frame + 2]


def latest_time(frame_times, first_frame, last_frame):
    return max(time for time in frame_times[first_frame : last_frame + 1] if time is not None)


def seek_by_time(frame_times, frame, last_frame):
    wanted, following = time_between_frames(frame_times, frame), time_after_frame(frame_times, frame)
    start = max(0.0, wanted - frame_times[0] - SEEK_MARGIN)
    end = latest_time(frame_times, frame, last_frame) - frame_times[0] + SEEK_MARGIN
    seek = ("-ss", f"{start:.6f}") if start > 0 else ()
    starts_at_the_wanted_frame = f"gte(selected_n\\,1)+lt(t\\,{following:.6f})"
    input_options = ("-copyts", *seek, "-t", f"{end - start:.6f}")
    return input_options, f"select=gte(t\\,{wanted:.6f})*({starts_at_the_wanted_frame})"


def select_by_number(frame):
    return f"select=gte(n\\,{frame})"


def start_after_seeking(path, size, filters, frame_times, frame, last_frame):
    input_options, selection = seek_by_time(frame_times, frame, last_frame)
    pictures = decode_pictures(path, size, [selection, *filters], input_options)
    first = next(pictures, None)
    if first is None:
        pictures.close()
        return None
    return first, pictures


def seeking_finds_frame(path, size, filters, frame_times, frame):
    started = start_after_seeking(path, size, filters, frame_times, frame, frame)
    if started is None:
        return False
    started[1].close()
    return True


def try_seeking(path, size, filters, frame_times, frame, last_frame):
    if last_frame is None and not seeking_finds_frame(path, size, filters, frame_times, frame):
        return None
    last_frame = len(frame_times) - 1 if last_frame is None else min(last_frame, len(frame_times) - 1)
    return start_after_seeking(path, size, filters, frame_times, frame, last_frame)


def seek_to_frame(path, size, filters, frame_times, frame, last_frame):
    version = file_version(path)
    if not can_seek_to(frame_times, frame) or version in FILES_WHERE_SEEKING_MISSED:
        return None
    started = try_seeking(path, size, filters, frame_times, frame, last_frame)
    if started is None:
        FILES_WHERE_SEEKING_MISSED.add(version)
    return started


def pictures_from_frame(path, size, filters, frame_times, frame, last_frame):
    if not frame:
        yield from decode_pictures(path, size, filters)
        return
    started = seek_to_frame(path, size, filters, frame_times, frame, last_frame)
    if started is None:
        yield from decode_pictures(path, size, [select_by_number(frame), *filters])
        return
    first, following = started
    with closing(following):
        yield first
        yield from following


def decode_frames(path, size, filters, frame_times, first_frame=0, last_frame=None):
    if first_frame >= len(frame_times):
        return
    with closing(pictures_from_frame(path, size, filters, frame_times, first_frame, last_frame)) as pictures:
        for number, picture in enumerate(pictures, first_frame):
            yield number, picture
            if number == last_frame:
                return
