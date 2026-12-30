import re
import subprocess
from unittest import mock

import numpy as np

import support

from shared.ffmpeg import ffmpeg_program, list_frame_times, probe_media, run_ffmpeg
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH, read_canvas_picture
from shared.video_colors import BT709_TAGS, RGB_TO_BT709, conversion_options, to_rgb
from shared import video_decoding
from shared.video_decoding import SEEK_MARGIN, decode_frames, decode_pictures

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
    return list(decode_pictures(path, BARS_SIZE, [filters]))[0]


def largest_error(picture):
    return int(abs(bar_centers(picture) - np.array(BAR_COLORS)).max())


class ColorConversionTest(support.TemporaryFolderTest):
    def test_reads_untagged_video_as_bt709(self):
        path = encode_bars(self.folder / "untagged.mp4", TO_BT709_UNTAGGED)
        video = probe_media(path)["video"]
        self.assertEqual(video["colors"], {"range": None, "matrix": None, "primaries": None, "transfer": None})
        self.assertLessEqual(largest_error(decode_first_picture(path, to_rgb(video))), 2)
        self.assertGreater(largest_error(decode_first_picture(path, "format=rgb24")), 15)

    def test_reads_untagged_packed_yuv_as_bt709(self):
        packed = TO_BT709_UNTAGGED.replace("format=yuv420p", "format=uyvy422")
        path = encode_bars(self.folder / "packed.nut", packed, ("-c:v", "rawvideo"))
        video = probe_media(path)["video"]
        self.assertEqual(video["pix"], "uyvy422")
        self.assertLessEqual(largest_error(decode_first_picture(path, to_rgb(video))), 3)
        self.assertGreater(largest_error(decode_first_picture(path, "format=rgb24")), 15)

    def test_leaves_pictures_without_a_color_matrix_alone(self):
        untagged = {"range": None, "matrix": None, "primaries": None, "transfer": None}
        for pixel_format in ("gbrp", "rgb24", "bgra", "gray", "ya8", "pal8", "x2rgb10le"):
            self.assertEqual(conversion_options({"pix": pixel_format, "colors": untagged}), [], pixel_format)
        for pixel_format in ("uyvy422", "yuyv422", "p010le", "nv12", "yuv420p"):
            options = conversion_options({"pix": pixel_format, "colors": untagged})
            self.assertEqual(options, ["in_color_matrix=bt709", "in_range=tv"], pixel_format)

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


def encode_test_pattern(path, *options, seconds=6):
    picture = ("-f", "lavfi", "-i", f"testsrc2=size=64x112:rate=24:duration={seconds}")
    run_ffmpeg(*picture, "-c:v", "libx264", "-bf", "3", "-pix_fmt", "yuv420p", *options, path)
    return path


class SeekingTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        self.use(encode_test_pattern(self.folder / "seek.mp4", "-g", "30"))

    def use(self, path):
        self.path = path
        self.filters = [to_rgb(probe_media(path)["video"])]
        self.times = list_frame_times(path)

    def decode(self, first_frame=0, last_frame=None, frame_times=None):
        times = frame_times or self.times
        return list(decode_frames(self.path, (64, 112), self.filters, times, first_frame, last_frame))

    def assert_seeks_exactly(self, firsts):
        everything = self.decode()
        self.assertEqual(len(everything), len(self.times))
        for first in firsts:
            frames = self.decode(first, first + 2)
            numbers = list(range(first, min(first + 3, len(everything))))
            self.assertEqual([number for number, _ in frames], numbers)
            for number, picture in frames:
                self.assertTrue(np.array_equal(picture, everything[number][1]), f"frame {number}")

    def far_from_the_start(self):
        return round(SEEK_MARGIN * 24) + 40

    def test_lists_the_time_of_every_frame(self):
        self.assertEqual(len(self.times), 144)
        self.assertAlmostEqual(self.times[25] - self.times[24], 1 / 24)

    def test_gives_the_same_frames_as_decoding_from_the_start(self):
        self.assert_seeks_exactly((1, 2, 29, 30, 31, self.far_from_the_start(), 142))

    def test_seeks_by_number_when_the_times_are_unknown(self):
        frames = self.decode(50, 50, [None] * 144)
        self.assertTrue(np.array_equal(frames[0][1], self.decode(50, 50)[0][1]))

    def test_counts_frames_when_seeking_misses_the_frame(self):
        frames = self.decode(60, 60, self.times_missing_frame(60))
        self.assertTrue(np.array_equal(frames[0][1], self.decode(60, 60)[0][1]))

    def decode_recording_commands(self, first_frame, last_frame, frame_times):
        with mock.patch.object(video_decoding.subprocess, "Popen", wraps=subprocess.Popen) as started:
            frames = self.decode(first_frame, last_frame, frame_times)
        return frames, [call.args[0] for call in started.call_args_list]

    def frames_decoded_by(self, command):
        """Lets FFmpeg repeat a decoding command and report how many frames it decoded."""
        verbose = [command[0], "-v", "verbose", *command[3:-3], "-f", "null", "-"]
        messages = subprocess.run(verbose, capture_output=True).stderr.decode()
        return int(re.search(r"(\d+) frames decoded", messages)[1])

    def times_missing_frame(self, frame):
        between = [self.times[frame - 1] + share / 24 for share in (0.25, 0.5, 0.75)]
        return [*self.times[: frame - 1], *between, *self.times[frame + 2 :]]

    def test_gives_up_soon_when_seeking_misses(self):
        self.use(encode_test_pattern(self.folder / "long.mp4", "-g", "30", seconds=30))
        for last_frame in (60, None):
            video_decoding.FILES_WHERE_SEEKING_MISSED.clear()
            frames, commands = self.decode_recording_commands(60, last_frame, self.times_missing_frame(60))
            self.assertTrue(np.array_equal(frames[0][1], self.decode(60, 60)[0][1]))
            self.assertIn("-ss", commands[0])
            self.assertLess(self.frames_decoded_by(commands[0]), 5 * 24)
            self.assertEqual(len(commands), 2)

    def test_does_not_try_seeking_again_where_it_missed(self):
        self.decode(60, 60, self.times_missing_frame(60))
        frames, commands = self.decode_recording_commands(90, 90, self.times)
        self.assertEqual(len(commands), 1)
        self.assertNotIn("-ss", commands[0])
        self.assertEqual(frames[0][0], 90)

    def test_gives_nothing_after_the_last_frame(self):
        self.assertEqual(self.decode(144, 150), [])

    def test_follows_the_edit_list_of_a_cut_clip(self):
        cut = self.folder / "cut.mp4"
        run_ffmpeg("-ss", 2.3, "-i", self.path, "-t", 3, "-c", "copy", cut)
        self.use(cut)
        self.assert_seeks_exactly((1, 30, self.far_from_the_start(), len(self.times) - 2))

    def test_finds_frames_in_a_transport_stream_with_long_groups(self):
        self.use(encode_test_pattern(self.folder / "long_groups.ts", "-g", "250", "-f", "mpegts"))
        self.assertGreater(self.times[0], 0)
        self.assert_seeks_exactly((1, self.far_from_the_start(), 100, 142))

    def test_finds_frames_in_a_clip_that_starts_late(self):
        self.use(encode_test_pattern(self.folder / "late.mp4", "-g", "30", "-output_ts_offset", "10"))
        self.assertAlmostEqual(self.times[0], 10, places=2)
        self.assert_seeks_exactly((1, self.far_from_the_start(), 142))

    def test_finds_frames_in_a_clip_with_a_changing_frame_rate(self):
        dropped = ("-vf", "select=lt(mod(n\\,6)\\,4)", "-fps_mode", "vfr", "-g", "30")
        self.use(encode_test_pattern(self.folder / "changing.mp4", *dropped))
        gaps = set(np.round(np.diff(self.times), 3).tolist())
        self.assertEqual(gaps, {round(1 / 24, 3), round(3 / 24, 3)})
        self.assert_seeks_exactly((1, 3, 4, self.far_from_the_start(), len(self.times) - 1))
