import cv2
import numpy as np

from clip_check.clip_frames import visible
from shared.errors import Stop
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH, read_canvas_picture
from shared.project_config import path_in_project

FEWEST_FEATURES = 20
FEWEST_MATCHES = 12
MARGIN_AROUND_PERSON = 90


def read_approved_picture(path, seconds):
    picture = read_canvas_picture(path, seconds)
    if picture is None:
        raise Stop(f"{path} has no picture at {seconds} s")
    return picture


def background_mask(joints):
    mask = np.full((CANVAS_HEIGHT, CANVAS_WIDTH), 255, np.uint8)
    person = visible(joints)[:, 0]
    if len(person):
        left = int(max(0, person.min() - MARGIN_AROUND_PERSON))
        right = int(min(CANVAS_WIDTH, person.max() + MARGIN_AROUND_PERSON))
        mask[:, left:right] = 0
        mask[int(CANVAS_HEIGHT * 0.72) :] = 255
    return mask


def find_features(picture, mask=None):
    return cv2.SIFT_create(3000).detectAndCompute(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), mask)


def matching_points(picture, mask, approved):
    points, descriptors = find_features(picture, mask)
    approved_points, approved_descriptors = find_features(approved)
    if descriptors is None or len(points) < FEWEST_FEATURES:
        return None
    pairs = cv2.BFMatcher().knnMatch(descriptors, approved_descriptors, k=2)
    clear = [best for best, second in pairs if best.distance < 0.75 * second.distance]
    if len(clear) < FEWEST_MATCHES:
        return None
    in_approved = np.float32([approved_points[match.trainIdx].pt for match in clear])
    in_picture = np.float32([points[match.queryIdx].pt for match in clear])
    return in_approved, in_picture


def brightness_at(picture, points):
    return np.mean([picture[int(y), int(x)].mean() for x, y in points])


def compare_with_approved(picture, mask, approved):
    points = matching_points(picture, mask, approved)
    if points is None:
        return None
    in_approved, in_picture = points
    transform, fits = cv2.estimateAffinePartial2D(in_approved, in_picture, ransacReprojThreshold=3)
    if transform is None or fits.sum() < FEWEST_MATCHES:
        return None
    fits = fits.ravel() == 1
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    center = transform @ np.array([CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2, 1])
    brightness = brightness_at(picture, in_picture[fits]) / brightness_at(approved, in_approved[fits])
    return [scale, center[0] - CANVAS_WIDTH / 2, center[1] - CANVAS_HEIGHT / 2, brightness, int(fits.sum())]


def match_background(clip, approved_at):
    path, _, seconds = approved_at.partition("@")
    seconds = float(seconds) if seconds else 0
    approved = read_approved_picture(path, seconds)
    frames = (0, clip.count // 2, clip.count - 1)
    comparisons = [
        compare_with_approved(picture, background_mask(clip.joints[frame]), approved)
        for frame, picture in zip(frames, clip.pictures_of_frames(frames), strict=True)
    ]
    comparisons = [comparison for comparison in comparisons if comparison]
    if not comparisons:
        return {"reference": path_in_project(path), "result": "too few background features to compare"}
    scale, right, down, brightness, points = np.median(np.array(comparisons), 0)
    return {
        "reference": path_in_project(path),
        "reference_time_s": seconds,
        "scale": round(scale, 3),
        "shift_px": [round(right), round(down)],
        "brightness_ratio": round(brightness, 3),
        "points": int(points),
    }
