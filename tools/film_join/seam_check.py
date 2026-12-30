from itertools import pairwise

import cv2
import numpy as np

from film_join.film_size import THUMBNAIL_SIZE

SUSPECT_BRIGHTNESS = 2
SUSPECT_SHIFT = 6
SUSPECT_STEP = 3
MEASURING_SIZE = (360, 640)
MEASURED_COLUMNS = slice(60, 320)
UPPER_ROWS, MIDDLE_ROWS = slice(50, 270), slice(290, 450)
FRAMES_AROUND = 12
WHOLE_THUMBNAIL = [0, 0, *THUMBNAIL_SIZE]


def frame_steps(thumbnails):
    gray = [cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(int) for picture in thumbnails]
    return np.array([0.0] + [float(abs(first - second).mean()) for first, second in pairwise(gray)])


def median_patch_colors(thumbnail, patches):
    return np.array(
        [np.median(thumbnail[top:bottom, left:right].reshape(-1, 3), 0) for left, top, right, bottom in patches],
        float,
    )


def brightness_change(before, after, patches):
    patches = [[value // 4 for value in patch] for patch in patches] or [WHOLE_THUMBNAIL]
    ratio = median_patch_colors(after, patches) / median_patch_colors(before, patches)
    return ((ratio - 1) * 100).mean(1).round(1).tolist()


def measuring_picture(picture):
    return cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), MEASURING_SIZE, interpolation=cv2.INTER_AREA)


def edge_strength(gray):
    edges = abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(edges, (0, 0), 2)


def shift_of_strong_edges(motion, edges, rows):
    motion, edges = motion[rows, MEASURED_COLUMNS], edges[rows, MEASURED_COLUMNS]
    return np.median(motion[edges > np.percentile(edges, 80)], 0)


def measure_shifts(before, after):
    before, after = measuring_picture(before), measuring_picture(after)
    optical_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    motion = optical_flow.calc(before, after, None) * 2
    edges = edge_strength(before)
    return [shift_of_strong_edges(motion, edges, rows) for rows in (UPPER_ROWS, MIDDLE_ROWS)]


def step_ratio(steps, frame):
    around = np.r_[steps[max(1, frame - FRAMES_AROUND) : frame], steps[frame + 1 : frame + FRAMES_AROUND + 1]]
    around = around[around > 0.05]
    return round(float(steps[frame] / (np.median(around) + 0.3)), 1) if len(around) else None


def judge_seam(brightness, shifts, ratio, is_eased):
    notes = []
    if max(map(abs, brightness)) > SUSPECT_BRIGHTNESS:
        notes.append("brightness jumps")
    if max(np.hypot(*shift) for shift in shifts) > SUSPECT_SHIFT and not is_eased:
        notes.append("position jumps, try ease_s or another cut")
    if ratio and ratio > SUSPECT_STEP:
        notes.append("sudden change")
    return notes


def compare_frames_at_seam(film, part, frame, rendered, steps):
    seam = part.first_frame
    patches = film.color_settings["patches"].values()
    brightness = brightness_change(rendered.thumbnails[frame - 1], rendered.thumbnails[frame], patches)
    shifts = measure_shifts(rendered.kept[seam - 1], rendered.kept[seam])
    ratio = step_ratio(steps, frame)
    upper, middle = [[round(float(value), 1) for value in shift] for shift in shifts]
    return {
        "notes": judge_seam(brightness, shifts, ratio, bool(part.ease_seconds)),
        "light_pct": brightness,
        "body_px": upper,
        "hand_px": middle,
        "step_ratio": ratio,
    }


def check_seams(film, rendered, first_film_frame):
    steps = frame_steps(rendered.thumbnails)
    seams = []
    for previous, part in pairwise(film.parts):
        frame = part.first_frame - first_film_frame
        if not 1 < frame < len(rendered.thumbnails) - 2:
            continue
        seam = {
            "at_s": round(part.first_frame / film.fps, 3),
            "a": previous.name,
            "b": part.name,
            "same": bool(previous.source and part.source),
            "notes": [],
        }
        if seam["same"]:
            seam |= compare_frames_at_seam(film, part, frame, rendered, steps)
        seams.append(seam)
    return seams
