import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

import support

from shared.errors import Stop
from shared.ffmpeg import FrameTicks, decode_and_count_frames, list_frame_times, read_frame_ticks, run_ffmpeg
from shared.numbered_pictures import PictureFolder
from shared.video_pictures import VideoPictures
from video_split.command_line import read_video
from video_split.frame_lengths import describe_frame_lengths
from video_split.picture_files import write_pictures

UNEVEN_TIMES = "100+N*20-gte(N\\,3)-gte(N\\,6)"
LONG_PAUSE = "N*20+gte(N\\,4)*200"


def encode_uneven_clip(path, frame_count=8, last_length=7, times=UNEVEN_TIMES):
    """Lets FFmpeg encode a clip that starts late and has frames of uneven length."""
    picture = ("-f", "lavfi", "-i", "testsrc=size=64x32:rate=30", "-frames:v", frame_count)
    timing = ("-vf", f"settb=1/600,setpts={times}", "-fps_mode", "passthrough", "-enc_time_base", "1/600")
    last = f"setts=duration=if(eq(N\\,{frame_count - 1})\\,{last_length}\\,DURATION)"
    codec = ("-video_track_timescale", "600", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-bsf:v", last)
    run_ffmpeg(*picture, *timing, *codec, path)
    return path


def damage_transport_stream(path):
    """Lets FFmpeg encode a transport stream and blanks some of its packets."""
    picture = ("-f", "lavfi", "-i", "testsrc2=size=64x96:rate=30", "-frames:v", 60)
    run_ffmpeg(*picture, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "10", path)
    content = bytearray(path.read_bytes())
    start, length = len(content) // 2 // 188 * 188, len(content) // 10 // 188 * 188
    content[start : start + length] = bytes(length)
    path.write_bytes(content)
    return path


class FrameTicksTest(support.TemporaryFolderTest):
    def test_reads_times_and_durations_in_ticks_of_the_video(self):
        ticks = read_frame_ticks(encode_uneven_clip(self.folder / "uneven.mp4"))
        self.assertEqual(ticks.time_base, Fraction(1, 600))
        self.assertEqual(ticks.times, [100, 120, 140, 159, 179, 199, 218, 238])
        self.assertEqual([ticks.shown_for(frame) for frame in range(8)], [20, 20, 19, 20, 20, 19, 20, 7])

    def test_times_in_seconds_stay_the_same(self):
        path = encode_uneven_clip(self.folder / "uneven.mp4")
        self.assertEqual(list_frame_times(path)[:2], [100 * (1 / 600), 120 * (1 / 600)])


class SplitVideoTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.video = encode_uneven_clip(self.folder / "uneven.mp4")
        self.out = self.folder / "pictures"

    def split(self, *options):
        return support.run_tool("split_video.py", self.video, self.out, *options)

    def assert_pictures_are_the_video(self, numbers):
        folder = PictureFolder(self.out)
        self.assertEqual(folder.numbers, numbers)
        decoded = VideoPictures(self.video, 0).pictures(numbers)
        for written, wanted in zip(folder.pictures(numbers), decoded, strict=True):
            np.testing.assert_array_equal(written, wanted)

    def test_writes_every_frame_once_as_the_repository_decodes_it(self):
        text = support.run_successfully(self.split())
        self.assertIn("8 pictures of 64x32, frames 0–7", text)
        self.assertIn("Frames last 20/600 s, except 2, 5 (19/600 s), 7 (7/600 s)", text)
        self.assert_pictures_are_the_video(list(range(8)))

    def test_does_not_repeat_frames_to_fill_a_long_pause(self):
        self.video = encode_uneven_clip(self.folder / "pause.mp4", times=LONG_PAUSE)
        support.run_successfully(self.split())
        self.assert_pictures_are_the_video(list(range(8)))

    def test_stops_when_the_video_does_not_decode_cleanly(self):
        self.video = damage_transport_stream(self.folder / "damaged.ts")
        result = self.split()
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("does not decode cleanly", result.text)
        self.assertFalse(self.out.exists())

    def test_damaged_sound_does_not_matter(self):
        """Lets FFmpeg write a clip whose sound is damaged after the start."""
        healthy, self.video = self.folder / "healthy.mp4", self.folder / "damaged_sound.mp4"
        sources = ("-f", "lavfi", "-i", "testsrc=size=64x32:duration=2", "-f", "lavfi", "-i", "sine=duration=2")
        run_ffmpeg(*sources, "-pix_fmt", "yuv420p", healthy)
        run_ffmpeg("-i", healthy, "-c", "copy", "-bsf:a", "noise=amount=20*gt(n\\,30)", self.video)
        self.assertFalse(decode_and_count_frames(self.video)[1])
        support.run_successfully(self.split())
        self.assert_pictures_are_the_video(list(range(50)))

    def test_notices_missing_pictures(self):
        def write_only_one(video_path, video, frames, folder):
            (folder / "000000.png").write_bytes(b"")

        video = read_video(self.video)
        with mock.patch("video_split.picture_files.extract_frames", write_only_one):
            self.assert_stops("FFmpeg wrote 1 of 8 pictures", write_pictures, self.video, video, range(8), self.out)
        self.assertFalse(self.out.exists())

    def test_keeps_the_source_numbers_of_a_range(self):
        support.run_successfully(self.split("--frames", "3-5"))
        self.assert_pictures_are_the_video([3, 4, 5])

    def test_refuses_frames_the_video_does_not_have(self):
        result = self.split("--frames", "5-8")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("the video has only the frames 0–7", result.text)
        self.assertFalse(self.out.exists())

    def test_refuses_a_folder_that_is_not_empty(self):
        self.out.mkdir()
        (self.out / "kept.txt").write_text("kept")
        result = self.split()
        self.assertIn("exists and is not an empty folder", result.text)
        self.assertEqual([path.name for path in self.out.iterdir()], ["kept.txt"])

    def test_fills_an_empty_folder_whose_name_has_a_percent_sign(self):
        self.out = self.folder / "100%d done"
        self.out.mkdir()
        support.run_successfully(self.split())
        self.assertEqual(len(PictureFolder(self.out).numbers), 8)

    def test_leaves_nothing_behind_when_ffmpeg_fails(self):
        def fail_halfway(*arguments):
            (self.out.parent / "half.png").write_text("")
            raise Stop("FFmpeg failed: disk full")

        video = read_video(self.video)
        with mock.patch("video_split.picture_files.run_ffmpeg", fail_halfway):
            self.assert_stops("disk full", write_pictures, self.video, video, range(8), self.out)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ["half.png", "uneven.mp4"])


class FrameLengthsTest(unittest.TestCase):
    def describe(self, times):
        ticks = FrameTicks(Fraction(1, 600), times, [20] * len(times))
        return describe_frame_lengths(ticks, range(len(times)))

    def test_says_when_all_frames_last_equally_long(self):
        self.assertEqual(self.describe([0, 20, 40]), "Every frame lasts 20/600 s")

    def test_sums_up_many_uneven_frames(self):
        times = [frame * 20 + frame // 2 for frame in range(40)]
        text = self.describe(times)
        self.assertEqual(text, "Frames do not last equally long: 19 differ from 20/600 s, from 20/600 s to 21/600 s")
