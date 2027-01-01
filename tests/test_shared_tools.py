import hashlib
import os
import sys
import wave
from unittest import mock

import numpy as np

import support

from shared import ffmpeg, python_environment
from shared.ffmpeg import (
    decode_and_count_frames,
    list_frame_times,
    probe_media,
    read_picture_stream,
    run_ffmpeg,
)
from shared.files import require_free_folder, sha256_of, unused_path
from shared.sound import SAMPLE_RATE, audible_range, write_stereo_wav
from shared.wording import counted


class FilesTest(support.TemporaryFolderTest, support.StopTest):
    def test_finds_the_next_unused_folder(self):
        wanted = self.folder / "review"
        self.assertEqual(unused_path(wanted), wanted)
        wanted.mkdir()
        (self.folder / "review_02").mkdir()
        self.assertEqual(unused_path(wanted).name, "review_03")

    def test_accepts_only_a_new_or_empty_folder(self):
        empty, full = self.folder / "empty", self.folder / "full"
        empty.mkdir()
        full.mkdir()
        (full / "mask.png").write_bytes(b"repaired by hand")
        require_free_folder(empty)
        require_free_folder(self.folder / "new")
        for taken in (full, full / "mask.png"):
            self.assert_stops("is not an empty folder", require_free_folder, taken)

    def test_computes_the_checksum_of_a_large_file(self):
        content = b"0123456789" * 200_000
        (self.folder / "large").write_bytes(content)
        self.assertEqual(sha256_of(self.folder / "large"), hashlib.sha256(content).hexdigest())

    def test_counts_nouns(self):
        self.assertEqual([counted(1, "frame"), counted(2, "frame")], ["1 frame", "2 frames"])


class SoundTest(support.TemporaryFolderTest):
    def test_writes_stereo_and_never_overwrites(self):
        samples = np.array([[1, -1], [300, 32767]])
        write_stereo_wav(self.folder / "line.wav", samples)
        with wave.open(str(self.folder / "line.wav")) as sound:
            self.assertEqual((sound.getnchannels(), sound.getframerate()), (2, SAMPLE_RATE))
            written = np.frombuffer(sound.readframes(2), "<i2").reshape(-1, 2)
        self.assertEqual(written.tolist(), samples.tolist())
        with self.assertRaises(FileExistsError):
            write_stereo_wav(self.folder / "line.wav", samples)

    def test_finds_where_sound_starts_and_ends(self):
        loudness = np.zeros(SAMPLE_RATE)
        self.assertIsNone(audible_range(loudness))
        loudness[4800:9601] = 5000
        self.assertEqual(audible_range(loudness), (0.1, 0.2))


class FfmpegTest(support.TemporaryFolderTest, support.StopTest):
    def test_describes_a_clip(self):
        media = probe_media(support.PROJECT_FOLDER / support.small_clip("one_second_sound.mp4", seconds=1, sound=True))
        untagged = {"range": None, "matrix": None, "primaries": None, "transfer": None}
        expected = {"codec": "h264", "size": [90, 160], "fps": 24.0, "pix": "yuv420p", "sar": "1:1", "colors": untagged}
        self.assertEqual(media["video"], expected)
        self.assertEqual(media["sound_streams"], 1)
        self.assertAlmostEqual(media["duration"], 1, delta=0.1)

    def test_reads_color_tags(self):
        line = "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), {}, 720x1280 [SAR 1:1], 30 fps"
        tags = {
            "yuv420p(tv, bt709, progressive)": ("tv", "bt709", "bt709", "bt709"),
            "yuv420p(tv, bt709/unknown/unknown, progressive)": ("tv", "bt709", None, None),
            "yuvj420p(pc, bt470bg/bt470bg/smpte170m)": ("pc", "bt470bg", "bt470bg", "smpte170m"),
            "yuv420p(progressive)": (None, None, None, None),
            "yuv420p(tv, bt709, top coded first (swapped))": ("tv", "bt709", "bt709", "bt709"),
            "yuv420p10le(tv, bt2020nc/bt2020/smpte2084)": ("tv", "bt2020nc", "bt2020", "smpte2084"),
            "gbrp(pc, gbr/bt709/iec61966-2-1, progressive)": ("pc", "gbr", "bt709", "iec61966-2-1"),
            "yuvj444p(pc, progressive)": ("pc", None, None, None),
            "yuv422p10le(tv, progressive)": ("tv", None, None, None),
            "uyvy422": (None, None, None, None),
        }
        for pixel_format, (color_range, matrix, primaries, transfer) in tags.items():
            video = read_picture_stream(line.format(pixel_format))
            self.assertEqual(video["pix"], pixel_format.split("(")[0])
            expected = {"range": color_range, "matrix": matrix, "primaries": primaries, "transfer": transfer}
            self.assertEqual(video["colors"], expected)

    def test_ignores_cover_pictures(self):
        cover = "  Stream #0:1: Video: mjpeg, yuvj420p, 600x600, 90k tbr (attached pic)"
        self.assertIsNone(read_picture_stream(cover))

    def test_counts_frames(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assertEqual(len(list_frame_times(clip)), 48)
        self.assertEqual(decode_and_count_frames(clip), (48, True))

    def test_lists_the_frame_times_of_an_unchanged_clip_once(self):
        clip = self.folder / "listed.mp4"
        clip.write_bytes((support.PROJECT_FOLDER / support.small_clip()).read_bytes())
        with mock.patch("shared.ffmpeg.decode_frame_times", wraps=ffmpeg.decode_frame_times) as decode:
            first = list_frame_times(clip)
            self.assertEqual(list_frame_times(clip), first)
            self.assertEqual(decode.call_count, 1)
            os.utime(clip, ns=(1, 1))
            self.assertEqual(list_frame_times(clip), first)
            self.assertEqual(decode.call_count, 2)

    def test_notices_a_damaged_clip(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assertTrue(decode_and_count_frames(clip)[1])
        damaged = bytearray(clip.read_bytes())
        middle = len(damaged) // 2
        damaged[middle : middle + 2000] = bytes(2000)
        (self.folder / "damaged.mp4").write_bytes(damaged)
        self.assertFalse(decode_and_count_frames(self.folder / "damaged.mp4")[1])

    def test_stops_when_a_file_is_missing_or_ffmpeg_fails(self):
        self.assert_stops("cannot find the file", probe_media, self.folder / "missing.mp4")
        self.assert_stops("FFmpeg failed", run_ffmpeg, "-i", self.folder / "missing.mp4", "-f", "null", "-")


class PythonEnvironmentTest(support.StopTest):
    def ensure(self, package, **environment):
        with mock.patch.dict(os.environ, environment), mock.patch("os.execv") as execute:
            python_environment.ensure_packages(package)
        return execute

    def test_stays_when_the_packages_are_there(self):
        self.ensure("json").assert_not_called()

    def test_switches_to_the_other_python(self):
        execute = self.ensure("no_such_package", PY=sys.executable)
        execute.assert_called_once_with(sys.executable, [sys.executable, "-B", *sys.argv])

    def test_explains_how_to_install(self):
        self.assert_stops("requirements.txt", self.ensure, "no_such_package", PY="/no/such/python")

    def test_does_not_switch_twice(self):
        environment = {"PY": sys.executable, python_environment.ALREADY_SWITCHED: "1"}
        self.assert_stops("needs a Python with no_such_package", self.ensure, "no_such_package", **environment)
