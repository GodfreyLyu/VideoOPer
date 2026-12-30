import cv2
import numpy as np
from PIL import Image

from shared.errors import Stop
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_SIZE, CANVAS_WIDTH, QUARTER_CANVAS_SIZE, open_on_canvas
from shared.missing_values import missing_values_allowed
from shared.wording import counted
from vision.people_locator import PeopleLocator

HALF_CANVAS_SIZE = (CANVAS_WIDTH // 2, CANVAS_HEIGHT // 2)
FEWEST_FRAMES = 12
LEAST_JOINT_CONFIDENCE = 0.3
FACE_SEARCH_FRAMES = 4
TYPICAL_HEAD_SIZE = 170
JOINTS = (
    "right_hand_joint",
    "left_hand_joint",
    "right_forearm_joint",
    "left_forearm_joint",
    "right_shoulder_1_joint",
    "left_shoulder_1_joint",
    "neck_1_joint",
    "right_ear_joint",
    "left_ear_joint",
    "right_eye_joint",
    "left_eye_joint",
    "head_joint",
)
WRISTS = slice(0, 2)
HEAD_AND_SHOULDERS = slice(4, None)
HEAD_AND_NECK = slice(6, None)


def open_clip(path, interval=None, frame_rate=None):
    start, seconds = (interval[0], interval[1] - interval[0]) if interval else (None, None)
    return open_on_canvas(path, start, seconds, frame_rate)


def half_size(picture):
    return cv2.resize(picture, HALF_CANVAS_SIZE, interpolation=cv2.INTER_AREA)


def quarter_size_gray(half_size_picture):
    gray = cv2.cvtColor(half_size_picture, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, QUARTER_CANVAS_SIZE, interpolation=cv2.INTER_AREA)


def read_half_size_frames(video, locator):
    half_size_frames = []
    for picture in video.pictures():
        locator.send(picture)
        half_size_frames.append(half_size(picture))
    if len(half_size_frames) < FEWEST_FRAMES:
        raise Stop(f"{video.path} has only {counted(len(half_size_frames), 'frame')}")
    return np.stack(half_size_frames)


def joints_of_main_person(people):
    positions = np.full((len(JOINTS), 2), np.nan)
    if people.get("bodies"):
        body = max(people["bodies"], key=len)
        for number, joint in enumerate(JOINTS):
            if joint in body and body[joint][2] > LEAST_JOINT_CONFIDENCE:
                positions[number] = body[joint][:2]
    return positions


def smooth_joints(joints):
    with missing_values_allowed():
        return np.stack([np.nanmedian(joints[max(0, i - 3) : i + 4], 0) for i in range(len(joints))])


def visible(points):
    return points[~np.isnan(points[:, 0])]


def shared_duration(source, clip):
    return min(source.duration, clip.duration)


class ClipFrames:
    def __init__(self, path, duration, interval=None, frame_rate=None):
        self.duration = duration
        self.video = open_clip(path, interval, frame_rate)
        with PeopleLocator(CANVAS_SIZE, self.video.description()) as locator:
            self.half_size = read_half_size_frames(self.video, locator)
            self.people = locator.people()
        self.count = len(self.half_size)
        self.gray = np.stack([quarter_size_gray(picture) for picture in self.half_size]).astype(np.float32)
        self.full_size = {}
        self.joints = smooth_joints(np.stack([joints_of_main_person(people) for people in self.people]))

    @property
    def frame_times(self):
        return (np.arange(self.count) + 0.5) * self.duration / self.count

    def frame_at(self, seconds):
        return int(np.clip(np.floor(seconds * self.count / self.duration + 1e-4), 0, self.count - 1))

    def frames_at(self, times):
        return [self.frame_at(seconds) for seconds in times]

    def pictures_of_frames(self, frames):
        missing = set(frames) - set(self.full_size)
        if missing:
            self.full_size |= self.video.pictures_of_frames(missing)
        return [self.full_size[frame] for frame in frames]

    def keep_pictures_at(self, times):
        self.pictures_of_frames(self.frames_at(times))

    def picture_at(self, seconds):
        return Image.fromarray(self.pictures_of_frames([self.frame_at(seconds)])[0])

    def face_near(self, seconds):
        wanted = self.frame_at(seconds)
        nearby = range(max(0, wanted - FACE_SEARCH_FRAMES), min(self.count, wanted + FACE_SEARCH_FRAMES + 1))
        for frame in sorted(nearby, key=lambda frame: abs(frame - wanted)):
            faces = self.people[frame].get("faces")
            if faces:
                x, y, width, height = max(faces, key=lambda face: face["box"][2])["box"]
                return x + width / 2, y + height / 2, max(width, height)
        return None

    def head_near(self, seconds):
        head = visible(self.joints[self.frame_at(seconds), HEAD_AND_NECK])
        x, y = head.mean(0) if len(head) else (CANVAS_WIDTH / 2, CANVAS_HEIGHT * 0.25)
        return self.face_near(seconds) or (x, y, TYPICAL_HEAD_SIZE)
