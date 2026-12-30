import hashlib
import os
import sys
import wave
from unittest import mock

import numpy as np

import support

from shared import python_environment
from shared.ffmpeg import (
    count_decoded_frames,
    count_stored_frames,
    decodes_without_errors,
    probe_media,
    read_picture_stream,
    run_ffmpeg,
)
from shared.files import sha256_of, unused_path
from shared.sound import SAMPLE_RATE, audible_range, write_stereo_wav
from shared.wording import counted


class FilesTest(support.TemporaryFolderTest):
    def test_finds_the_next_unused_folder(self):
        wanted = self.folder / "review"
        self.assertEqual(unused_path(wanted), wanted)
        wanted.mkdir()
        (self.folder / "review_02").mkdir()
        self.assertEqual(unused_path(wanted).name, "review_03")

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
        self.assertEqual(media["video"], {"codec": "h264", "size": [90, 160], "fps": 24.0, "pix": "yuv420p"})
        self.assertEqual(media["sound_streams"], 1)
        self.assertAlmostEqual(media["duration"], 1, delta=0.1)

    def test_ignores_cover_pictures(self):
        cover = "  Stream #0:1: Video: mjpeg, yuvj420p, 600x600, 90k tbr (attached pic)"
        self.assertIsNone(read_picture_stream(cover))

    def test_counts_frames(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assertEqual([count_stored_frames(clip), count_decoded_frames(clip)], [48, 48])

    def test_notices_a_damaged_clip(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assertTrue(decodes_without_errors(clip))
        damaged = bytearray(clip.read_bytes())
        middle = len(damaged) // 2
        damaged[middle : middle + 2000] = bytes(2000)
        (self.folder / "damaged.mp4").write_bytes(damaged)
        self.assertFalse(decodes_without_errors(self.folder / "damaged.mp4"))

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
