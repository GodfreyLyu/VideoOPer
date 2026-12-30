import cv2
import numpy as np

from color_match.color_space import protect_highlights
from film_join.film_size import HEIGHT, WIDTH


def cover_trimmed_edges(picture, trim):
    left, right, top, bottom = [trim.get(edge, 0) for edge in ("left", "right", "top", "bottom")]
    picture = picture.copy()
    if left:
        picture[:, :left] = picture[:, left : left + 1]
    if right:
        picture[:, WIDTH - right :] = picture[:, WIDTH - right - 1 : WIDTH - right]
    if top:
        picture[:top] = picture[top]
    if bottom:
        picture[HEIGHT - bottom :] = picture[HEIGHT - bottom - 1]
    return picture


def move_by_whole_pixels(picture, right, down):
    rows = np.clip(np.arange(HEIGHT) - down, 0, HEIGHT - 1)
    columns = np.clip(np.arange(WIDTH) - right, 0, WIDTH - 1)
    return picture[rows][:, columns]


def scale_and_move(picture, scale, right, down):
    transform = np.float32([[scale, 0, WIDTH / 2 * (1 - scale) + right], [0, scale, HEIGHT / 2 * (1 - scale) + down]])
    return cv2.warpAffine(picture, transform, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def adjust_position(picture, trim, move, scale):
    right, down = move or (0, 0)
    scale = scale or 1
    if trim:
        picture = cover_trimmed_edges(picture, trim)
    if scale != 1 or right != int(right) or down != int(down):
        return scale_and_move(picture, scale, right, down)
    return move_by_whole_pixels(picture, int(right), int(down)) if right or down else picture


def read_gain_steps(gain):
    if not gain:
        return None
    return gain if isinstance(gain[0], list) else [[0, gain]]


def apply_gain(picture, gain_steps, clip_frame, protects_highlights):
    frames = [frame for frame, _ in gain_steps]
    gain = [np.interp(clip_frame, frames, [colors[channel] for _, colors in gain_steps]) for channel in range(3)]
    brighter = picture * np.array(gain, np.float32)
    limited = protect_highlights(brighter) if protects_highlights else np.minimum(brighter, 1)
    return limited.astype(np.float32)
