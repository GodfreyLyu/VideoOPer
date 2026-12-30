import subprocess
import tempfile

import numpy as np

from shared.errors import Stop
from shared.ffmpeg import ffmpeg_program

PIPE_BUFFER = 10**7
SEEK_MARGIN = 1.5


def start_decoder(path, filters, input_options, output_options, messages):
    """Starts FFmpeg, which writes the decoded pictures as raw RGB to a pipe."""
    command = [ffmpeg_program(), "-v", "error", "-nostdin", *map(str, input_options), "-i", str(path)]
    command += ["-map", "0:v:0", *map(str, output_options), "-fps_mode", "passthrough", "-vf", filters]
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


def decode_all_pictures(path, size, filters, input_options=(), output_options=()):
    return np.stack(list(decode_pictures(path, size, filters, input_options, output_options)))


def time_between_frames(frame_times, frame):
    return (frame_times[frame - 1] + frame_times[frame]) / 2


def seek_to_frame(frame_times, frame):
    if not frame:
        return (), ""
    if frame_times[frame] is None:
        return (), f"select=gte(n\\,{frame}),"
    wanted = time_between_frames(frame_times, frame)
    start = wanted - frame_times[0] - SEEK_MARGIN
    seek = ("-ss", f"{start:.6f}") if start > 0 else ()
    return ("-copyts", *seek), f"select=gte(t\\,{wanted:.6f}),"


def decode_frames(path, size, filters, frame_times, first_frame=0, last_frame=None):
    input_options, selection = seek_to_frame(frame_times, first_frame)
    pictures = decode_pictures(path, size, selection + filters, input_options)
    try:
        for number, picture in enumerate(pictures, first_frame):
            yield number, picture
            if number == last_frame:
                return
    finally:
        pictures.close()
