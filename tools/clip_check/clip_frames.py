import cv2
import numpy as np
from PIL import Image

from shared.errors import Stop
from shared.ffmpeg import run_ffmpeg
from shared.missing_values import missing_values_allowed
from shared.wording import counted
from vision.apple_vision import locate_people

WIDTH, HEIGHT = 720, 1280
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


def extract_frames(path, folder, interval=None, frame_rate=None):
    """Lets FFmpeg write every frame as a 720x1280 image, with black bars where the shape differs."""
    folder.mkdir()
    start = ["-ss", interval[0]] if interval else []
    length = ["-t", interval[1] - interval[0]] if interval else []
    fit = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=area"
    center = f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
    filters = ",".join([f"fps={frame_rate}"] * bool(frame_rate) + [fit, center])
    stream = ["-map", "0:v:0", "-an", "-vf", filters, "-fps_mode", "passthrough", "-q:v", 2]
    run_ffmpeg(*start, "-i", path, *length, *stream, folder / "%05d.jpg")
    files = sorted(folder.glob("*.jpg"))
    if len(files) < FEWEST_FRAMES:
        raise Stop(f"{path} has only {counted(len(files), 'frame')}")
    return files


def half_size(file):
    return cv2.resize(cv2.imread(str(file)), (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA)


def quarter_size_gray(half_size_picture):
    gray = cv2.cvtColor(half_size_picture, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)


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
    def __init__(self, path, folder, duration, interval=None, frame_rate=None):
        self.duration = duration
        self.files = extract_frames(path, folder, interval, frame_rate)
        self.count = len(self.files)
        self.half_size = np.stack([half_size(file) for file in self.files])
        self.gray = np.stack([quarter_size_gray(picture) for picture in self.half_size]).astype(np.float32)
        self.people = locate_people(self.files)
        self.joints = smooth_joints(np.stack([joints_of_main_person(people) for people in self.people]))

    @property
    def frame_times(self):
        return (np.arange(self.count) + 0.5) * self.duration / self.count

    def frame_at(self, seconds):
        return int(np.clip(np.floor(seconds * self.count / self.duration + 1e-4), 0, self.count - 1))

    def frames_at(self, times):
        return [self.frame_at(seconds) for seconds in times]

    def picture_at(self, seconds):
        return Image.open(self.files[self.frame_at(seconds)]).convert("RGB")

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
        x, y = head.mean(0) if len(head) else (WIDTH / 2, HEIGHT * 0.25)
        return self.face_near(seconds) or (x, y, TYPICAL_HEAD_SIZE)
