import subprocess
import tempfile

from shared.errors import Stop
from shared.ffmpeg import ffmpeg_program


def raw_picture_command(size, frame_rate):
    command = [ffmpeg_program(), "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    return [*command, "-s", "{}x{}".format(*size), "-framerate", str(frame_rate), "-i", "pipe:0"]


def send_pictures(encoder, pictures):
    try:
        for picture in pictures:
            encoder.stdin.write(picture)
    except BrokenPipeError:
        pass


def close_input(encoder):
    try:
        encoder.stdin.close()
    except BrokenPipeError:
        pass


def end_reason(code, messages):
    messages.seek(0)
    text = messages.read().decode(errors="replace")[-600:].strip()
    end = f"it was ended by signal {-code}" if code < 0 else f"it ended with code {code}"
    return f"{end}: {text}" if text else f"{end} without a message"


def encode_pictures(command, pictures):
    """Runs an FFmpeg command that encodes the raw RGB pictures it reads from a pipe."""
    with tempfile.TemporaryFile() as messages:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=messages)
        try:
            send_pictures(encoder, pictures)
            close_input(encoder)
            if code := encoder.wait():
                raise Stop("FFmpeg could not encode the pictures, " + end_reason(code, messages))
        finally:
            encoder.kill()
            close_input(encoder)
            encoder.wait()
