import subprocess

import numpy as np

from film_join.film_size import HEIGHT, WIDTH
from shared.ffmpeg import ffmpeg_program

BYTES_PER_FRAME = WIDTH * HEIGHT * 3
PIPE_BUFFER = 10**7


def start_decoder(path):
    """Starts FFmpeg, which writes every frame in film size as raw RGB to a pipe."""
    filters = f"scale={WIDTH}:{HEIGHT}:in_color_matrix=bt709:in_range=tv,format=rgb24"
    command = [ffmpeg_program(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0"]
    command += ["-fps_mode", "passthrough", "-vf", filters, "-f", "rawvideo", "-"]
    return subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=PIPE_BUFFER)


def decode_clip(path, last_frame=None):
    decoder = start_decoder(path)
    number = 0
    try:
        while last_frame is None or number <= last_frame:
            pixels = decoder.stdout.read(BYTES_PER_FRAME)
            if len(pixels) < BYTES_PER_FRAME:
                break
            yield number, np.frombuffer(pixels, np.uint8).reshape(HEIGHT, WIDTH, 3)
            number += 1
    finally:
        decoder.kill()
        decoder.stdout.close()
        decoder.wait()
