import cv2
import numpy as np

MOST_POINTS = 200
CORNER_QUALITY = 0.005
POINT_DISTANCE = 5
WINDOW = {"winSize": (31, 31), "maxLevel": 3, "criteria": (3, 40, 0.005)}
LARGEST_RETURN_ERROR = 1
LARGEST_DEVIATION = 3
LEAST_POINTS = 6
LEAST_SHARE_OF_POINTS = 0.2
STANDING_STILL = np.eye(2, 3)
NOT_FOUND = np.full((2, 3), np.nan)


def find_points(picture, box):
    left, top, right, bottom = [max(0, round(edge)) for edge in box]
    area = np.zeros_like(picture)
    area[top:bottom, left:right] = 255
    points = cv2.goodFeaturesToTrack(picture, MOST_POINTS, CORNER_QUALITY, POINT_DISTANCE, mask=area)
    return np.empty((0, 2), np.float32) if points is None else points[:, 0]


def carry(motion, points):
    return (points @ motion[:, :2].T + motion[:, 2]).astype(np.float32)


def find_again(before, after, points, expected):
    found_points, found, _ = cv2.calcOpticalFlowPyrLK(
        before, after, points, expected.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **WINDOW
    )
    return found_points, found[:, 0] > 0


def follow_points(before, after, points, expected):
    moved, found = find_again(before, after, points, expected)
    returned, found_back = find_again(after, before, moved, points)
    return moved, found & found_back & (np.linalg.norm(returned - points, axis=1) < LARGEST_RETURN_ERROR)


def fit_motion(points, moved, least_points):
    if len(points) < least_points:
        return NOT_FOUND
    motion, agreeing = cv2.estimateAffinePartial2D(points, moved, ransacReprojThreshold=LARGEST_DEVIATION)
    return NOT_FOUND if motion is None or agreeing.sum() < least_points else motion


def is_found(motion):
    return bool(np.isfinite(motion).all())


class PartTracker:
    def __init__(self, picture, box):
        self.reference = self.last_picture = picture
        self.points = find_points(picture, box)
        self.least_points = max(LEAST_POINTS, LEAST_SHARE_OF_POINTS * len(self.points))
        self.last_motion = STANDING_STILL

    @property
    def has_points(self):
        return len(self.points) >= self.least_points

    def motion_since(self, earlier_picture, earlier_points, picture, expected_motion):
        expected = carry(expected_motion, self.points)
        moved, followed = follow_points(earlier_picture, picture, earlier_points, expected)
        return fit_motion(self.points[followed], moved[followed], self.least_points)

    def find_near(self, picture, expected_motion):
        if not (self.has_points and is_found(expected_motion)):
            return NOT_FOUND
        return self.motion_since(self.reference, self.points, picture, expected_motion)

    def follow(self, picture):
        motion = self.find_near(picture, self.last_motion)
        if self.has_points and not is_found(motion):
            last_points = carry(self.last_motion, self.points)
            motion = self.motion_since(self.last_picture, last_points, picture, self.last_motion)
        if is_found(motion):
            self.last_picture, self.last_motion = picture, motion
        return motion


def follow_boxes(placed, boxes, pictures, start):
    trackers = [PartTracker(start, placed.box_to_measure(box)) for box in boxes]
    return [[placed.motion_in_film(tracker.follow(picture)) for tracker in trackers] for picture in pictures]


def track_boxes(placed, boxes, numbers, reference):
    start = next(placed.forwards([reference]))
    position = numbers.index(reference)
    earlier = follow_boxes(placed, boxes, placed.backwards(numbers[:position]), start)
    later = follow_boxes(placed, boxes, placed.forwards(numbers[position:]), start)
    return np.array([*reversed(earlier), *later]).swapaxes(0, 1)
