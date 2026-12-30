import subprocess

import numpy as np

import support

from shared.ffmpeg import ffmpeg_program, list_frame_times, probe_media, run_ffmpeg
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH, read_canvas_picture
from shared.video_colors import BT709_TAGS, RGB_TO_BT709, to_rgb
from shared.video_decoding import SEEK_MARGIN, decode_all_pictures, decode_frames

BAR_COLORS = [[235, 235, 235], [235, 235, 16], [16, 235, 235], [16, 235, 16], [235, 16, 235], [235, 16, 16]]
BAR_WIDTH, BARS_HEIGHT = 32, 64
UNTAGGED = "setparams=range=unknown:colorspace=unknown:color_primaries=unknown:color_trc=unknown"
TO_BT601 = "scale=out_color_matrix=bt601:out_range=tv,format=yuv420p"
TAGGED_BT601 = (
    "-colorspace",
    "bt470bg",
    "-color_primaries",
    "bt470bg",
    "-color_trc",
    "smpte170m",
    "-color_range",
    "tv",
)
TO_BT709_UNTAGGED = f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,{UNTAGGED}"
BARS_SIZE = (BAR_WIDTH * len(BAR_COLORS), BARS_HEIGHT)


def color_bars():
    bars = np.repeat(np.array(BAR_COLORS, np.uint8)[None], BARS_HEIGHT, 0)
    return np.repeat(bars, BAR_WIDTH, 1)


def encode_bars(path, filters, tags=()):
    """Lets FFmpeg encode the color bars without loss, with the given conversion and tags."""
    raw = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "{}x{}".format(*BARS_SIZE), "-r", "24", "-i", "pipe:0")
    command = [ffmpeg_program(), "-v", "error", "-y", *raw, "-vf", filters, "-c:v", "libx264", "-qp", "0", *tags]
    subprocess.run([*command, str(path)], input=np.tile(color_bars(), (3, 1, 1)).tobytes(), check=True)
    return path


def bar_centers(picture):
    centers = np.arange(len(BAR_COLORS)) * BAR_WIDTH + BAR_WIDTH // 2
    return picture[BARS_HEIGHT // 2, centers].astype(int)


def decode_first_picture(path, filters):
    return decode_all_pictures(path, BARS_SIZE, filters)[0]


def largest_error(picture):
    return int(abs(bar_centers(picture) - np.array(BAR_COLORS)).max())


class ColorConversionTest(support.TemporaryFolderTest):
    def test_reads_untagged_video_as_bt709(self):
        path = encode_bars(self.folder / "untagged.mp4", TO_BT709_UNTAGGED)
        video = probe_media(path)["video"]
        self.assertEqual(video["colors"], {"range": None, "matrix": None, "primaries": None, "transfer": None})
        self.assertLessEqual(largest_error(decode_first_picture(path, to_rgb(video))), 2)
        self.assertGreater(largest_error(decode_first_picture(path, "format=rgb24")), 15)

    def test_follows_the_tags_of_bt601_video(self):
        path = encode_bars(self.folder / "bt601.mp4", TO_BT601, TAGGED_BT601)
        video = probe_media(path)["video"]
        self.assertEqual(video["colors"]["matrix"], "bt470bg")
        self.assertLessEqual(largest_error(decode_first_picture(path, to_rgb(video))), 2)
        forced_bt709 = "scale=in_color_matrix=bt709:in_range=tv,format=rgb24"
        self.assertGreater(largest_error(decode_first_picture(path, forced_bt709)), 15)

    def test_tags_encoded_video_as_bt709(self):
        path = encode_bars(self.folder / "bt709.mp4", RGB_TO_BT709, BT709_TAGS)
        colors = probe_media(path)["video"]["colors"]
        self.assertEqual(colors, {"range": "tv", "matrix": "bt709", "primaries": "bt709", "transfer": "bt709"})
        self.assertLessEqual(largest_error(decode_first_picture(path, to_rgb(probe_media(path)["video"]))), 2)


class CanvasTest(support.TemporaryFolderTest):
    def test_fits_a_square_picture_between_black_bars(self):
        path = self.folder / "square.png"
        run_ffmpeg("-f", "lavfi", "-i", "color=c=white:s=200x200", "-frames:v", 1, path)
        picture = read_canvas_picture(path)
        self.assertEqual(picture.shape, (CANVAS_HEIGHT, CANVAS_WIDTH, 3))
        column = picture[:, CANVAS_WIDTH // 2].mean(1)
        self.assertEqual(np.flatnonzero(column > 128)[[0, -1]].tolist(), [280, 999])


class SeekingTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        self.path = self.folder / "seek.mp4"
        picture = ("-f", "lavfi", "-i", "testsrc2=size=64x112:rate=24:duration=6")
        run_ffmpeg(*picture, "-c:v", "libx264", "-g", "30", "-bf", "3", "-pix_fmt", "yuv420p", self.path)
        self.filters = to_rgb(probe_media(self.path)["video"])
        self.times = list_frame_times(self.path)

    def decode(self, first_frame=0, last_frame=None):
        return list(decode_frames(self.path, (64, 112), self.filters, self.times, first_frame, last_frame))

    def test_lists_the_time_of_every_frame(self):
        self.assertEqual(len(self.times), 144)
        self.assertAlmostEqual(self.times[25] - self.times[24], 1 / 24)

    def test_gives_the_same_frames_as_decoding_from_the_start(self):
        everything = self.decode()
        far_from_the_start = round(SEEK_MARGIN * 24) + 40
        for first in (1, 2, 29, 30, 31, far_from_the_start, 142):
            frames = self.decode(first, first + 2)
            self.assertEqual([number for number, _ in frames], list(range(first, min(first + 3, 144))))
            for number, picture in frames:
                self.assertTrue(np.array_equal(picture, everything[number][1]), f"frame {number}")

    def test_seeks_by_number_when_the_times_are_unknown(self):
        frames = list(decode_frames(self.path, (64, 112), self.filters, [None] * 144, 50, 50))
        self.assertTrue(np.array_equal(frames[0][1], self.decode(50, 50)[0][1]))
