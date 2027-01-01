from pathlib import Path

from shared.errors import Stop
from shared.ffmpeg import delivered_picture_size, list_frame_times, probe_media
from shared.video_colors import to_rgb
from shared.video_decoding import decode_frames


class VideoPictures:
    is_lossless = False

    def __init__(self, path, first_number):
        self.path = Path(path)
        self.video = probe_media(path)["video"]
        if not self.video or not list_frame_times(path):
            raise Stop(f"{path} has no picture")
        self.first_number = first_number
        self.frame_times = list_frame_times(path)
        self.size = delivered_picture_size(path)
        self.numbers = list(range(first_number, first_number + len(self.frame_times)))

    def pictures(self, numbers):
        first_frame, last_frame = numbers[0] - self.first_number, numbers[-1] - self.first_number
        filters = [to_rgb(self.video)]
        for _, picture in decode_frames(self.path, self.size, filters, self.frame_times, first_frame, last_frame):
            yield picture
