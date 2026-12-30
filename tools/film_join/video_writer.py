import subprocess

from film_join.film_size import HEIGHT, WIDTH
from shared.ffmpeg import ffmpeg_program
from shared.video_colors import BT709_TAGS, RGB_TO_BT709

DRAFT_QUALITY = ("-preset", "veryfast", "-crf", "21")
FILM_QUALITY = ("-preset", "slow", "-crf", "15")


def start_encoder(file, frame_rate, is_draft):
    """Starts FFmpeg, which reads raw RGB frames from a pipe and encodes them as H.264."""
    command = [ffmpeg_program(), "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(frame_rate), "-i", "pipe:0"]
    command += ["-vf", f"{RGB_TO_BT709},setsar=1"]
    command += ["-an", "-map_metadata", "-1", "-c:v", "libx264", *(DRAFT_QUALITY if is_draft else FILM_QUALITY)]
    command += [*BT709_TAGS, "-movflags", "+faststart", str(file)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


class VideoWriter:
    def __init__(self, file, frame_rate, is_draft):
        self.file = file
        self.encoder = start_encoder(file, frame_rate, is_draft)

    def write(self, picture):
        self.encoder.stdin.write(picture)

    def close_input(self):
        try:
            self.encoder.stdin.close()
        except BrokenPipeError:
            pass

    def finish(self):
        self.close_input()
        succeeded = self.encoder.wait() == 0
        with self.encoder.stderr as messages:
            return succeeded, messages.read().decode()

    def abandon(self):
        self.encoder.kill()
        self.encoder.wait()
        self.close_input()
        self.encoder.stderr.close()
        self.file.unlink(missing_ok=True)
