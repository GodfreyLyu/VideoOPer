import subprocess
import wave

import cv2
import numpy as np

from shared.errors import Stop
from shared.ffmpeg import ffmpeg_program
from shared.sound import SAMPLE_RATE

WIDTH, HEIGHT = 720, 1280


def smooth_noise(seed, scale, strength):
    random = np.random.default_rng(seed)
    small = random.normal(0, 1, (HEIGHT // scale, WIDTH // scale, 1)).astype(np.float32)
    return cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)[..., None] * strength


def draw_room(wall, desk, cloth):
    picture = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    picture[:] = wall
    picture[1040:] = desk
    cv2.ellipse(picture, (360, 890), (330, 150), 0, 0, 360, cloth, -1)
    cv2.rectangle(picture, (60, 160), (240, 560), [value * 0.72 for value in wall], -1)
    cv2.circle(picture, (150, 300), 46, [value * 0.5 for value in wall], -1)
    return picture + smooth_noise(1, 4, 3) + smooth_noise(2, 24, 4)


def draw_line(picture, start, end, color, width):
    start, end = [(int(across), int(down)) for across, down in (start, end)]
    cv2.line(picture, start, end, color, width, cv2.LINE_AA)


def draw_finger(picture, across, down, number, color):
    base = (across - 45 + number * 24, down + 34)
    tip = (across - 70 + number * 28, down + 108 - abs(number - 1.5) * 10)
    draw_line(picture, base, tip, [value * 0.8 for value in color], 25)
    draw_line(picture, base, tip, color, 20)


def draw_hand(picture, across, down, color):
    draw_line(picture, (across + 40, down - 60), (across + 230, down - 420), color, 74)
    cv2.ellipse(picture, (int(across), int(down)), (70, 58), 20, 0, 360, color, -1, cv2.LINE_AA)
    for number in range(4):
        draw_finger(picture, across, down, number, color)
    draw_line(picture, (across - 50, down), (across - 112, down + 34), color, 24)


def hand_position(source_second):
    across = 340 + 120 * np.sin(1.9 * source_second) + 26 * np.sin(5.3 * source_second)
    return across, 800 + 70 * np.sin(1.3 * source_second + 0.8)


def frame_times(start, end, frame_rate):
    return start + (np.arange(round((end - start) * frame_rate)) + 0.5) / frame_rate


def start_encoder(path, frame_rate):
    """Starts FFmpeg, which reads raw frames from its standard input."""
    raw_frames = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(frame_rate))
    to_video_colors = ("-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    encoding = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "16")
    color_tags = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709")
    command = [ffmpeg_program(), "-v", "error", "-y", *raw_frames, "-i", "pipe:0"]
    return subprocess.Popen([*command, *to_video_colors, *encoding, *color_tags, str(path)], stdin=subprocess.PIPE)


def draw_frame(number, source_second, background, grain, skin):
    picture = background + np.roll(grain, (number * 148 % HEIGHT, number * 92 % WIDTH), (0, 1))
    if source_second is not None:
        draw_hand(picture, *hand_position(source_second), skin)
    return picture


def write_video(path, source_seconds, frame_rate, background, skin, change_frame=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    grain = smooth_noise(3, 4, 2.5)
    encoder = start_encoder(path, frame_rate)
    for number, source_second in enumerate(source_seconds):
        picture = draw_frame(number, source_second, background, grain, skin)
        if change_frame:
            picture = change_frame(number, picture)
        encoder.stdin.write(np.clip(picture, 0, 255).astype(np.uint8).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise Stop(f"could not make {path}")


def humming(seconds, pitch):
    time = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    beat = np.clip(np.sin(2 * np.pi * 2.2 * time - 0.6), 0, 1) ** 0.6
    tones = sum(np.sin(2 * np.pi * pitch * overtone * time) / overtone for overtone in (1, 2, 3, 4))
    samples = tones * beat * 6000
    fade = SAMPLE_RATE // 50
    samples[:fade] *= np.linspace(0, 1, fade)
    samples[-fade:] *= np.linspace(1, 0, fade)
    return samples


def write_humming(path, seconds, pitch):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as sound:
        sound.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        sound.writeframes(humming(seconds, pitch).astype("<i2").tobytes())
