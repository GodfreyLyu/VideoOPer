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
from film_join.dialogue import place_line, place_moved_line, prepare_dialogue
from film_join.mouth_alignment import (
    MouthAlignment,
    MouthAndVoice,
    WindowShift,
    align_to_mouth,
    window_length,
    describe_mouth_alignment,
    reason_not_to_move,
)
from film_join.report import film_overview
from film_join.speech_envelope import speech_envelope
from shared.ffmpeg import ffmpeg_program
from shared.sound import SAMPLE_RATE, write_stereo_wav
from vision import people_locator

FRAME_RATE = 30
CLIP_RATE = 24
LINE_STARTS_IN_CLIP = 1.0
LINE_SECONDS = 5.5
FILM_SECONDS = 8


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


def unrelated_mouth_and_voice(seed, seconds=10):
    random = np.random.default_rng(seed)
    frames = np.arange(seconds * FRAME_RATE)
    mouth = 0.4 * syllable_volume(seconds, seed)(frames / FRAME_RATE)
    times = np.arange(seconds * SAMPLE_RATE) / SAMPLE_RATE
    sound = 8000 * random.normal(0, 1, len(times)) * syllable_volume(seconds, seed + 100)(times)
    voice = speech_envelope(sound, FRAME_RATE, 0, len(frames))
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
        self.assertRegex(alignment.reason, r"the voice is 0\.30 s late, more than 0\.25 s")

    def test_never_moves_a_line_whose_voice_belongs_to_another_mouth(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                self.assertIsNone(align_to_mouth(unrelated_mouth_and_voice(seed), 1 / FRAME_RATE).moved_seconds)

    def test_uses_windows_that_overlap_by_half_at_most(self):
        starts = [window.start_seconds for window in align_to_mouth(mouth_and_voice(4.4), 1 / FRAME_RATE).windows]
        self.assertGreaterEqual(min(np.diff(starts)), window_length(mouth_and_voice(0)) / FRAME_RATE / 2 - 0.05)

    def test_refuses_a_shift_that_fits_the_windows_but_not_the_whole_line(self):
        measured = mouth_and_voice(4.4)
        with mock.patch("film_join.mouth_alignment.whole_line_match", return_value=0.1):
            alignment = align_to_mouth(measured, 1 / FRAME_RATE)
        self.assertIsNone(alignment.moved_seconds)
        self.assertIn("over the whole line mouth and voice match only 0.10", alignment.reason)

    def test_says_when_a_line_is_too_short(self):
        measured = mouth_and_voice(2, seconds=5)
        self.assertEqual(align_to_mouth(measured, 1 / FRAME_RATE).reason, "the line is shorter than 5 s of speech")

    def test_needs_the_mouth_in_view(self):
        measured = mouth_and_voice(2)
        measured.mouth[100:110] = np.nan
        measured.mouth[160:170] = np.nan
        alignment = align_to_mouth(measured, 1 / FRAME_RATE)
        self.assertIsNone(alignment.moved_seconds)
        self.assertIn("in view in", alignment.reason)


class AcceptanceRuleTest(support.unittest.TestCase):
    def reason(self, measured_windows):
        return reason_not_to_move(measured_windows, 1 / FRAME_RATE)

    def test_moves_when_every_rule_holds(self):
        self.assertEqual(self.reason(windows(0.1, 0.11, 0.09)), "")

    def test_needs_three_windows(self):
        self.assertIn("in view in 2 windows of speech, 3 are needed", self.reason(windows(0.1, 0.1)))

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
    samples = np.round(noisy_voice(LINE_SECONDS, start=LINE_STARTS_IN_CLIP)).astype("<i2")
    if not path.exists():
        write_stereo_wav(path, np.repeat(samples[:, None], 2, 1))
    return name, LINE_STARTS_IN_CLIP + late_seconds


def lips_opened_by(opening):
    return [[40, 80], [50, 80 - opening / 2], [60, 80], [50, 80 + opening / 2]]


def face_from_brightness(frame):
    opening = float(frame.mean()) / 255 * 20
    return {"faces": [{"box": [0, 0, 100, 100], "le": [[40, 50]], "re": [[60, 50]], "mouth": lips_opened_by(opening)}]}


class FakeVisionPipe:
    started = []

    def __init__(self, what, size):
        self.sizes = []
        self.people = []
        FakeVisionPipe.started.append(self)

    def __exit__(self, *error):
        pass

    def send(self, frame):
        self.sizes.append(frame.shape)
        self.people.append(face_from_brightness(frame))

    def descriptions(self):
        return self.people


@contextlib.contextmanager
def fake_vision(folder):
    FakeVisionPipe.started = []
    with (
        mock.patch.object(people_locator, "PEOPLE_CACHE", folder / "people_cache"),
        mock.patch.object(people_locator, "VisionPipe", FakeVisionPipe),
    ):
        yield FakeVisionPipe.started


class FollowMouthTest(support.TemporaryFolderTest):
    def write_film(self, late_seconds, follow_mouth=True):
        file, at = write_voice("voice_for_mouth.wav", late_seconds)
        line = {"name": "Line1", "text": "text", "file": file, "at": at, "follow_mouth": follow_mouth}
        clip = write_brightness_clip("mouth.mp4", FILM_SECONDS)
        film = {
            "episode": "EP01",
            "phase": "Phase5",
            "fps": FRAME_RATE,
            "parts": [{"name": "A", "file": clip, "to": FILM_SECONDS}],
            "voice": [line],
        }
        path = self.folder / "film.json"
        path.write_text(json.dumps(film), encoding="utf-8")
        return path

    def test_moves_the_line_and_records_it(self):
        with fake_vision(self.folder):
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
        with fake_vision(self.folder):
            job = load_job(self.write_film(0.4))
        line = job.dialogue.lines[0]
        self.assertIsNone(line.mouth.moved_seconds)
        self.assertAlmostEqual(line.audible_seconds[0], LINE_STARTS_IN_CLIP + 0.4, delta=0.02)
        self.assertIn("Watch the lips", "\n".join(film_overview(job.film, job.dialogue, {})))

    def test_leaves_lines_alone_without_follow_mouth(self):
        with fake_vision(self.folder) as started:
            job = load_job(self.write_film(0.1, follow_mouth=False))
        self.assertEqual(started, [])
        self.assertIsNone(job.dialogue.lines[0].mouth)
        self.assertAlmostEqual(job.dialogue.lines[0].audible_seconds[0], LINE_STARTS_IN_CLIP + 0.1, delta=0.02)

    def test_keeps_a_line_that_would_run_past_the_film(self):
        file, _ = write_voice("voice_for_mouth.wav", 0)
        alignment = MouthAlignment(moved_seconds=-0.1)
        line = place_moved_line(
            {"name": "Line1", "text": "text", "file": file, "at": 0}, FILM_SECONDS * SAMPLE_RATE, alignment
        )
        self.assertIsNone(alignment.moved_seconds)
        self.assertIn("run past the film", alignment.reason)
        self.assertLess(line.audible_seconds[0], 0.05)


class LineOverlapTest(support.TemporaryFolderTest):
    def prepare(self, moved_seconds):
        file, _ = write_voice("voice_for_mouth.wav", 0)
        first = {"name": "A", "text": "text", "file": file, "at": 0.5, "follow_mouth": True}
        last_sound = place_line(first, 20 * SAMPLE_RATE).audible_seconds[1]
        voice = [first, {"name": "B", "text": "text", "file": file, "at": last_sound + 0.1}]
        film = SimpleNamespace(seconds=20, config={"voice": voice})
        moved = MouthAlignment(agreeing_windows=3, late_seconds=-moved_seconds, moved_seconds=moved_seconds)
        with mock.patch("film_join.dialogue.align_line_to_mouth", return_value=moved):
            return prepare_dialogue(film).lines[0]

    def test_keeps_a_line_in_place_when_moving_it_would_overlap_the_next(self):
        line = self.prepare(0.2)
        self.assertIsNone(line.mouth.moved_seconds)
        self.assertEqual(line.mouth.reason, "moving it would overlap B")
        self.assertAlmostEqual(line.audible_seconds[0], 0.5, delta=0.01)

    def test_moves_a_line_when_there_is_room(self):
        line = self.prepare(-0.2)
        self.assertEqual(line.mouth.moved_seconds, -0.2)
        self.assertAlmostEqual(line.audible_seconds[0], 0.3, delta=0.01)


class OverlapChainTest(support.TemporaryFolderTest):
    def prepare_chain(self):
        file, _ = write_voice("voice_for_mouth.wav", 0)
        first_sound, last_sound = place_line(
            {"name": "A", "text": "t", "file": file, "at": 0}, 40 * SAMPLE_RATE
        ).audible_seconds
        starts = [0.5]
        for gap in (0.1, 0.1, 2):
            starts.append(starts[-1] + last_sound - first_sound + gap)
        voice = [
            {"name": name, "text": "text", "file": file, "at": at, "follow_mouth": name != "C"}
            for name, at in zip("ABCD", starts, strict=True)
        ]
        film = SimpleNamespace(seconds=40, config={"voice": voice})
        moves = [MouthAlignment(late_seconds=-moved, moved_seconds=moved) for moved in (0.2, 0.2, -0.2)]
        with mock.patch("film_join.dialogue.align_line_to_mouth", side_effect=moves):
            return {line.name: line for line in prepare_dialogue(film).lines}

    def test_puts_back_a_line_whose_neighbour_was_put_back(self):
        lines = self.prepare_chain()
        self.assertIsNone(lines["B"].mouth.moved_seconds)
        self.assertEqual(lines["B"].mouth.reason, "moving it would overlap C")
        self.assertIsNone(lines["A"].mouth.moved_seconds)
        self.assertEqual(lines["A"].mouth.reason, "moving it would overlap B")
        self.assertAlmostEqual(lines["A"].audible_seconds[0], 0.5, delta=0.01)

    def test_keeps_a_move_that_has_room(self):
        lines = self.prepare_chain()
        self.assertEqual(lines["D"].mouth.moved_seconds, -0.2)


class MovedPiecesTest(support.TemporaryFolderTest):
    def test_moves_every_piece_of_a_line(self):
        file, _ = write_voice("voice_for_mouth.wav", 0)
        settings = {"name": "A", "text": "text", "file": file, "pieces": [[0, 1, 2], [2, 3, 5]]}
        placed, moved = place_line(settings, 10 * SAMPLE_RATE), place_line(settings, 10 * SAMPLE_RATE, -0.25)
        shift = round(0.25 * SAMPLE_RATE)
        np.testing.assert_array_equal(moved.samples[:-shift], placed.samples[shift:])


class MouthModesTest(support.TemporaryFolderTest):
    def write_film(self):
        return FollowMouthTest.write_film(self, 0.1)

    def test_looking_for_cut_points_does_not_look_at_the_mouth(self):
        with fake_vision(self.folder) as started:
            job = load_job(self.write_film(), follow_mouths=False)
        self.assertEqual(started, [])
        self.assertIsNone(job.dialogue.lines[0].mouth)

    def test_keeps_the_line_in_place_without_apple_vision(self):
        with mock.patch("film_join.mouth_alignment.vision_is_available", return_value=False):
            line = load_job(self.write_film()).dialogue.lines[0]
        self.assertIn("needs macOS", line.mouth.reason)
        self.assertAlmostEqual(line.audible_seconds[0], LINE_STARTS_IN_CLIP + 0.1, delta=0.02)

    def test_streams_small_frames_to_apple_vision_and_keeps_what_it_found(self):
        with fake_vision(self.folder) as started:
            first = load_job(self.write_film()).dialogue.lines[0]
            sent = [size for pipe in started for size in pipe.sizes]
            again = load_job(self.write_film()).dialogue.lines[0]
        self.assertEqual(len(started), 1)
        self.assertEqual(set(sent), {(640, 360, 3)})
        self.assertEqual(again.mouth.moved_seconds, first.mouth.moved_seconds)
        self.assertAlmostEqual(first.mouth.moved_seconds, -0.1, delta=0.02)
