import contextlib
import csv
import io
import json
import subprocess
from types import SimpleNamespace
from unittest import mock

import numpy as np

import support

from film_join.command_line import join, load_job, needs_sound_comparison
from film_join.dialogue import place_moved_line
from film_join.mouth_alignment import (
    MouthAlignment,
    MouthAndVoice,
    WindowShift,
    align_to_mouth,
    describe_mouth_alignment,
    reason_not_to_move,
)
from film_join.report import film_overview
from film_join.speech_envelope import speech_envelope
from shared.ffmpeg import ffmpeg_program
from shared.sound import SAMPLE_RATE, write_stereo_wav

FRAME_RATE = 30
CLIP_RATE = 24
LINE_STARTS_IN_CLIP = 1.0


def syllable_volume(seconds, seed=4):
    volumes = np.random.default_rng(seed).random(round(seconds * 5) + 2) ** 2
    return lambda times: np.interp(np.asarray(times) * 5, np.arange(len(volumes)), volumes)


VOLUME = syllable_volume(8)


def noisy_voice(seconds, late_seconds=0.0, start=0.0):
    times = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    noise = np.random.default_rng(1).normal(0, 1, len(times))
    return 8000 * noise * VOLUME(start + times - late_seconds)


def mouth_and_voice(late_frames, seconds=8):
    frames = np.arange(seconds * FRAME_RATE)
    mouth = 0.4 * VOLUME(frames / FRAME_RATE)
    voice = speech_envelope(noisy_voice(seconds, late_frames / FRAME_RATE), FRAME_RATE, 0, len(frames))
    return MouthAndVoice(mouth, voice, 0, FRAME_RATE, (15, len(frames) - 15))


def windows(*lates, match=0.8, second_match=0.2):
    return [WindowShift(number * 0.5, late, match, second_match) for number, late in enumerate(lates)]


class SpeechEnvelopeTest(support.unittest.TestCase):
    def tone(self, frequency, seconds=1):
        times = np.arange(seconds * SAMPLE_RATE) / SAMPLE_RATE
        return 8000 * np.sin(2 * np.pi * frequency * times)

    def test_keeps_the_speech_band_only(self):
        inside, below, above = [
            np.median(speech_envelope(self.tone(frequency), FRAME_RATE, 0, FRAME_RATE))
            for frequency in (2000, 200, 6000)
        ]
        self.assertGreater(inside - below, 5)
        self.assertGreater(inside - above, 5)

    def test_follows_the_loudness_frame_by_frame(self):
        sound = self.tone(1500, 2)
        sound[:SAMPLE_RATE] *= 0.1
        envelope = speech_envelope(sound, FRAME_RATE, 0, 2 * FRAME_RATE)
        self.assertAlmostEqual(envelope[45] - envelope[15], np.log(100), delta=0.1)


class AlignmentTest(support.unittest.TestCase):
    def test_recovers_a_shift_between_frames(self):
        alignment = align_to_mouth(mouth_and_voice(4.4), 1 / FRAME_RATE)
        self.assertEqual(alignment.reason, "")
        self.assertAlmostEqual(alignment.moved_seconds * FRAME_RATE, -4.4, delta=0.25)
        self.assertGreaterEqual(alignment.agreeing_windows, 3)
        self.assertIn("ms earlier to follow the mouth", describe_mouth_alignment("Line1", alignment))

    def test_does_not_move_by_more_than_the_largest_shift(self):
        alignment = align_to_mouth(mouth_and_voice(9), 1 / FRAME_RATE)
        self.assertIsNone(alignment.moved_seconds)
        self.assertAlmostEqual(alignment.late_seconds, 0.3, delta=0.01)
        self.assertRegex(alignment.reason, r"the voice is 30\d ms late, more than 250 ms")

    def test_needs_the_mouth_in_view(self):
        measured = mouth_and_voice(2)
        measured.mouth[100:110] = np.nan
        measured.mouth[160:170] = np.nan
        alignment = align_to_mouth(measured, 1 / FRAME_RATE)
        self.assertIsNone(alignment.moved_seconds)
        self.assertIn("in view for", alignment.reason)


class AcceptanceRuleTest(support.unittest.TestCase):
    def reason(self, measured_windows):
        return reason_not_to_move(measured_windows, 1 / FRAME_RATE)

    def test_moves_when_every_rule_holds(self):
        self.assertEqual(self.reason(windows(0.1, 0.11, 0.09)), "")

    def test_needs_three_windows(self):
        self.assertIn("2 windows of speech, 3 are needed", self.reason(windows(0.1, 0.1)))

    def test_refuses_a_weak_peak(self):
        self.assertIn("match too weakly, at best 0.25", self.reason(windows(0.1, 0.1, 0.1, match=0.25)))

    def test_refuses_an_ambiguous_peak(self):
        self.assertIn("another shift", self.reason(windows(0.1, 0.1, 0.1, match=0.6, second_match=0.5)))

    def test_refuses_windows_that_disagree(self):
        self.assertIn("disagree", self.reason(windows(0, 0.1, 0.2, -0.15)))

    def test_accepts_a_peak_without_a_second_one(self):
        self.assertEqual(self.reason(windows(0.1, 0.1, 0.1, second_match=np.nan)), "")


class FallbackTest(support.unittest.TestCase):
    def test_asks_for_eyes_and_compares_with_the_clip_sound(self):
        alignment = MouthAlignment(reason="the windows disagree about the shift")
        line = SimpleNamespace(name="Line1", lips=False, mouth=alignment)
        self.assertTrue(needs_sound_comparison(line))
        self.assertIn("not moved, the windows disagree", describe_mouth_alignment("Line1", alignment))
        self.assertIn("Watch the lips", describe_mouth_alignment("Line1", alignment))

    def test_a_moved_line_needs_no_comparison_unless_asked(self):
        moved = MouthAlignment(moved_seconds=-0.1)
        self.assertFalse(needs_sound_comparison(SimpleNamespace(lips=False, mouth=moved)))
        self.assertTrue(needs_sound_comparison(SimpleNamespace(lips=True, mouth=moved)))
        self.assertFalse(needs_sound_comparison(SimpleNamespace(lips=False, mouth=None)))


def write_brightness_clip(name, seconds):
    path = support.PROJECT_FOLDER / name
    if path.exists():
        return name
    levels = 40 + 170 * VOLUME(np.arange(seconds * CLIP_RATE) / CLIP_RATE)
    frames = np.repeat(levels.astype(np.uint8)[:, None, None], 160 * 90, 1).reshape(-1, 160, 90)
    raw = ("-f", "rawvideo", "-pix_fmt", "gray", "-s", "90x160", "-r", str(CLIP_RATE), "-i", "-")
    encoding = ("-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(path))
    subprocess.run([ffmpeg_program(), "-v", "error", *raw, *encoding], input=frames.tobytes(), check=True)
    return name


def write_voice(name, late_seconds):
    path = support.PROJECT_FOLDER / name
    samples = np.round(noisy_voice(4, start=LINE_STARTS_IN_CLIP)).astype("<i2")
    if not path.exists():
        write_stereo_wav(path, np.repeat(samples[:, None], 2, 1))
    return name, LINE_STARTS_IN_CLIP + late_seconds


def face_from_brightness(frame):
    opening = float(frame.mean()) / 255 * 20
    return {
        "faces": [
            {"box": [0, 0, 100, 100], "le": [[40, 50]], "re": [[60, 50]], "mouth": [[50, 80], [50, 80 + opening]]}
        ]
    }


def fake_vision():
    return mock.patch(
        "film_join.mouth_on_screen.locate_people_in_frames", lambda frames: [face_from_brightness(f) for f in frames]
    )


class FollowMouthTest(support.TemporaryFolderTest):
    def write_film(self, late_seconds, follow_mouth=True):
        file, at = write_voice("voice_for_mouth.wav", late_seconds)
        line = {"name": "Line1", "text": "text", "file": file, "at": at, "follow_mouth": follow_mouth}
        clip = write_brightness_clip("mouth.mp4", 6)
        film = {
            "episode": "EP01",
            "phase": "Phase5",
            "fps": FRAME_RATE,
            "parts": [{"name": "A", "file": clip, "to": 6}],
            "voice": [line],
        }
        path = self.folder / "film.json"
        path.write_text(json.dumps(film), encoding="utf-8")
        return path

    def test_moves_the_line_and_records_it(self):
        with fake_vision():
            job = load_job(self.write_film(0.1))
        line = job.dialogue.lines[0]
        self.assertAlmostEqual(line.mouth.moved_seconds, -0.1, delta=0.02)
        self.assertAlmostEqual(line.audible_seconds[0], LINE_STARTS_IN_CLIP, delta=0.02)
        options = SimpleNamespace(start=None, end=None, draft=False, out=self.folder / "joined")
        with contextlib.redirect_stdout(io.StringIO()):
            join(job, options)
        report = (self.folder / "joined/report.md").read_text(encoding="utf-8")
        record = json.loads((self.folder / "joined/join.json").read_text(encoding="utf-8"))
        with open(self.folder / "joined/Timeline.csv", encoding="utf-8-sig") as timeline:
            rows = list(csv.DictReader(timeline))
        self.assertIn("Mouth, Line1: moved", report)
        self.assertAlmostEqual(record["mouth"]["Line1"]["moved_s"], -0.1, delta=0.02)
        self.assertIn("to follow the mouth", rows[-1]["note"])

    def test_keeps_a_line_that_is_too_far_off_and_asks_for_eyes(self):
        with fake_vision():
            job = load_job(self.write_film(0.4))
        line = job.dialogue.lines[0]
        self.assertIsNone(line.mouth.moved_seconds)
        self.assertAlmostEqual(line.audible_seconds[0], LINE_STARTS_IN_CLIP + 0.4, delta=0.02)
        self.assertIn("Watch the lips", "\n".join(film_overview(job.film, job.dialogue, {})))

    def test_leaves_lines_alone_without_follow_mouth(self):
        with mock.patch("film_join.mouth_on_screen.locate_people_in_frames") as vision:
            job = load_job(self.write_film(0.1, follow_mouth=False))
        vision.assert_not_called()
        self.assertIsNone(job.dialogue.lines[0].mouth)
        self.assertAlmostEqual(job.dialogue.lines[0].audible_seconds[0], LINE_STARTS_IN_CLIP + 0.1, delta=0.02)

    def test_keeps_a_line_that_would_run_past_the_film(self):
        file, _ = write_voice("voice_for_mouth.wav", 0)
        alignment = MouthAlignment(moved_seconds=-0.1)
        line = place_moved_line({"name": "Line1", "text": "text", "file": file, "at": 0}, 6 * SAMPLE_RATE, alignment)
        self.assertIsNone(alignment.moved_seconds)
        self.assertIn("run past the film", alignment.reason)
        self.assertLess(line.audible_seconds[0], 0.05)
