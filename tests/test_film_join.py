import copy
import json
from unittest import mock

import cv2
import numpy as np

import support

from film_join.command_line import check_names
from film_join.cut_points import closest_cut_points
from film_join.dialogue import Dialogue, prepare_dialogue
from film_join.film import Film, group_nearby_frames
from film_join.film_renderer import ClipReader, render_film
from film_join.film_size import HEIGHT, WIDTH
from film_join.frame_adjustments import adjust_position, apply_gain
from film_join.frame_plan import plan_frames
from film_join.lip_sync import compare_with_clip_sound, describe_lip_sync, loudness_curve, measure_lip_sync
from film_join.picture_shift import measure_shift
from film_join.seam_check import judge_seam, step_ratio
from shared.ffmpeg import decode_and_count_frames, probe_media
from shared.sound import SAMPLE_RATE, write_stereo_wav


def two_clips():
    support.small_clip()
    return {
        "fps": 30,
        "parts": [
            {"name": "A", "file": "clip.mp4", "to": 1.0},
            {"name": "B", "file": "clip.mp4", "to": 2.0, "clip_from_s": 0.5},
        ],
    }


def two_clips_with_source():
    config = two_clips()
    config["parts"] = [
        {"name": "A", "file": "clip.mp4", "to": 1.0, "source": [0, 2]},
        {"name": "B", "file": "clip.mp4", "to": 2.0, "source": [0.5, 2.5]},
    ]
    return config


def turned_clip(name, size):
    stored = support.PROJECT_FOLDER / support.small_clip(f"stored_{name}", size=size)
    support.turn_clip(stored, support.PROJECT_FOLDER / name, 90)
    return name


def changed(config, change):
    config = copy.deepcopy(config)
    change(config)
    return config


def syllables(seconds, seed=2):
    time = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    volumes = np.random.default_rng(seed).random(round(seconds * 8) + 1)
    return np.sin(2 * np.pi * 220 * time) * np.interp(time * 8, range(len(volumes)), volumes)


def recording(name, seconds, volume=6000):
    path = support.PROJECT_FOLDER / name
    if not path.exists():
        samples = np.round(syllables(seconds) * volume).astype("<i2")
        write_stereo_wav(path, np.repeat(samples[:, None], 2, 1))
    return name


class TimelineTest(support.StopTest):
    def test_explains_every_mistake(self):
        mistakes = [
            (lambda film: film.update(x=1), "unknown item in film.json: x"),
            (lambda film: film.update(parts=[]), "parts is empty"),
            (lambda film: film["parts"][0].update(x=1), "unknown item in A: x"),
            (lambda film: film["parts"][0].pop("to"), "one of the parts has no to"),
            (lambda film: film["parts"][1].update(name="A"), "every part needs its own name"),
            (lambda film: film["parts"][1].update(to=0.5), "must be later than the end of the previous part"),
            (lambda film: film["parts"][1].update(to=9), "does not reach 9 s of the film"),
            (lambda film: film["parts"][1].update(lag=[[1, 0], [0, 0]]), "not in time order"),
            (lambda film: film["parts"][1].update(lag=[[0, 0], [0.5, -0.9]]), "would run backwards"),
            (lambda film: film["parts"][0].update(ease_s=0.2), "the first part has nothing before it"),
            (lambda film: film["parts"][1].update(file=support.small_clip("wide.mp4", size="160x90")), "not 9:16"),
            (lambda film: film["parts"][1].update(file="missing.mp4"), "cannot find the file"),
            (
                lambda film: film["parts"][1].update(file=support.clip_without_frames("lost.mp4")),
                "lost.mp4 has no picture",
            ),
        ]
        for change, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, Film, changed(two_clips(), change))

    def test_judges_a_turned_clip_by_the_picture_it_shows(self):
        config = two_clips()
        config["parts"][1]["file"] = turned_clip("turned_upright.mp4", "160x90")
        Film(config)
        config["parts"][1]["file"] = turned_clip("turned_wide.mp4", "90x160")
        self.assert_stops("turned_wide.mp4 is 160x90, not 9:16", Film, config)

    def test_checks_parts_that_follow_the_source(self):
        mistakes = [
            (lambda film: film.update(main_at_s=0.5), "starts before main_at_s"),
            (lambda film: film["parts"][1].update(dissolve_s=0.2), "would ghost the motion"),
            (lambda film: film["parts"][1].update(source=[1.5, 3.5]), "starts too early"),
        ]
        for change, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, Film, changed(two_clips_with_source(), change))

    def test_checks_the_length_needed_for_a_dissolve(self):
        config = two_clips()
        config["parts"][0]["clip_from_s"] = 0.9
        config["parts"][1]["dissolve_s"] = 0.5
        self.assert_stops("needs 0.5 s more of the previous part", Film, config)

    def test_checks_episode_and_phase(self):
        self.assert_stops("episode must match", check_names, {"episode": "1", "phase": "Phase5"})
        self.assert_stops("phase may only contain", check_names, {"episode": "EP01", "phase": "a b"})


class FramePlanTest(support.unittest.TestCase):
    def plan(self, config):
        film = Film(config)
        plan = plan_frames(film, 0, film.frame_count)
        self.assertEqual(sum(repeats for _, repeats in plan), film.frame_count)
        return [recipe for recipe, repeats in plan for _ in range(repeats)]

    def test_plays_every_part_at_its_own_speed(self):
        frames = self.plan(two_clips())
        self.assertEqual([frames[0].clip_frame, frames[29].clip_frame], [0, 23])
        self.assertEqual([frames[30].clip_frame, frames[59].clip_frame], [12, 35])

    def test_follows_the_source_and_corrects_the_timing(self):
        config = two_clips_with_source()
        self.assertEqual(self.plan(config)[30].clip_frame, 12)
        config["parts"][1]["lag"] = [[0, 0.25]]
        self.assertEqual(self.plan(config)[30].clip_frame, 18)

    def test_the_main_part_may_start_later_in_the_source(self):
        config = two_clips_with_source() | {"source_from_s": 10}
        config["parts"][0]["source"], config["parts"][1]["source"] = [10, 12], [10.5, 12.5]
        self.assertEqual(self.plan(config), self.plan(two_clips_with_source()))

    def test_eases_only_the_start_of_a_part(self):
        frames = self.plan(changed(two_clips_with_source(), lambda film: film["parts"][1].update(ease_s=0.4)))
        shares = [frame.ease_share for frame in frames]
        self.assertEqual([shares[29], shares[30], shares[43]], [0, 1, 0])
        self.assertEqual(shares[30:], sorted(shares[30:], reverse=True))

    def test_dissolves_from_the_previous_part(self):
        frames = self.plan(changed(two_clips(), lambda film: film["parts"][1].update(dissolve_s=0.2)))
        dissolve = frames[30:36]
        self.assertEqual([frame.dissolve_from for frame in dissolve], [0] * 6)
        self.assertEqual(dissolve[0].previous_clip_frame, 24)
        opacities = [frame.opacity for frame in dissolve]
        self.assertTrue(0 < opacities[0] < opacities[-1] < 1)
        self.assertEqual((frames[36].dissolve_from, frames[36].opacity), (None, 1))


class FrameAdjustmentTest(support.unittest.TestCase):
    def setUp(self):
        self.picture = np.random.default_rng(4).integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)

    def test_moves_right_and_down(self):
        moved = adjust_position(self.picture, None, [3, 2], None)
        np.testing.assert_array_equal(moved[2:, 3:], self.picture[:-2, :-3])

    def test_covers_trimmed_edges_with_the_next_line(self):
        trimmed = adjust_position(self.picture, {"left": 2, "bottom": 1}, None, None)
        np.testing.assert_array_equal(trimmed[10, :3], self.picture[[10] * 3, [2] * 3])
        np.testing.assert_array_equal(trimmed[-1, 5:], self.picture[-2, 5:])

    def test_scales_around_the_center(self):
        smooth = cv2.GaussianBlur(self.picture, (0, 0), 6)
        scaled = adjust_position(smooth, None, None, 1.02)
        difference = scaled[HEIGHT // 2, WIDTH // 2].astype(int) - smooth[HEIGHT // 2, WIDTH // 2]
        self.assertLessEqual(abs(difference).max(), 2)

    def test_gain_changes_over_time_and_stays_in_range(self):
        picture = np.full((4, 4, 3), 0.8, np.float32)
        steps = [[0, [1.0, 1, 1]], [10, [1.0, 1, 2]]]
        self.assertAlmostEqual(float(apply_gain(picture, steps, 5, False)[0, 0, 2]), 1.0)
        self.assertAlmostEqual(float(apply_gain(picture, steps, 1, False)[0, 0, 2]), 0.88, places=5)
        self.assertLess(float(apply_gain(picture, steps, 10, True)[0, 0, 2]), 1.0)


class RenderTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.file = self.folder / "film.mp4"

    def test_blends_two_parts_during_a_dissolve(self):
        config = two_clips()
        config["parts"][0]["tone"] = {"gamma": 3}
        config["parts"][1]["dissolve_s"] = 0.4
        rendered = render_film(Film(config), self.file, 27, 45, is_draft=True, keep=[29])
        brightness = [float(picture.mean()) for picture in rendered.thumbnails]
        self.assertEqual(decode_and_count_frames(self.file)[0], 18)
        self.assertEqual(list(rendered.kept), [29])
        self.assertTrue(brightness[2] < brightness[5] < brightness[9] < brightness[15])

    def test_never_overwrites_a_film(self):
        self.file.touch()
        self.assert_stops("will not be overwritten", render_film, Film(two_clips()), self.file)

    def test_removes_an_unfinished_film(self):
        with mock.patch("film_join.film_renderer.write_frames", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                render_film(Film(two_clips()), self.file)
        self.assertFalse(self.file.exists())

    def test_starts_decoding_at_the_first_frame_it_needs(self):
        film = Film(two_clips())
        everything = dict(film.decode(film.parts[0]))
        reader = ClipReader(film, film.parts[0], 44)
        self.assertTrue(np.array_equal(reader.read(45), everything[45]))
        reader.close()

    def test_reads_scattered_frames_like_decoding_from_the_start(self):
        film = Film(two_clips())
        everything = dict(film.decode(film.parts[0]))
        pictures = film.read_frames(film.parts[0], [47, 3, 4, 40])
        for number, picture in zip([47, 3, 4, 40], pictures, strict=True):
            self.assertTrue(np.array_equal(picture, everything[number]))

    def test_groups_frames_that_are_close_together(self):
        self.assertEqual(group_nearby_frames({200, 1, 51, 2, 50}, 10), [[1, 2], [50, 51], [200]])

    def test_notices_a_clip_that_ends_early(self):
        film = Film(two_clips())
        reader = ClipReader(film, film.parts[0], 0)
        self.assert_stops("A ended after 48 frames while decoding", reader.read, 60)
        reader.close()


class PictureShiftTest(support.unittest.TestCase):
    def test_measures_how_far_a_picture_moved(self):
        noise = np.random.default_rng(6).random((160, 90)).astype(np.float32)
        picture = cv2.GaussianBlur(noise, (0, 0), 3) * 4
        shift = measure_shift(picture, np.roll(picture, 3, 1))
        self.assertAlmostEqual(float(np.median(shift[0])), 3, delta=0.2)
        self.assertAlmostEqual(float(np.median(shift[1])), 0, delta=0.2)


class SeamTest(support.unittest.TestCase):
    def test_names_what_jumps(self):
        still = [np.zeros(2), np.zeros(2)]
        moved = [np.zeros(2), np.array([8.0, 0])]
        self.assertEqual(judge_seam([0.5], still, 1.0, False), [])
        self.assertEqual(judge_seam([3.0], still, 1.0, False), ["brightness jumps"])
        self.assertEqual(judge_seam([0.0], moved, 4.0, False)[1], "sudden change")
        self.assertEqual(judge_seam([0.0], moved, 1.0, True), [])

    def test_compares_a_step_with_the_steps_around_it(self):
        steps = np.ones(30)
        steps[15] = 5.2
        self.assertEqual(step_ratio(steps, 15), 4.0)
        self.assertIsNone(step_ratio(np.zeros(30), 15))

    def test_suggests_cut_points_with_some_distance(self):
        differences = {100: 5.0, 101: 4.0, 110: 6.0, 120: 7.0, 130: 8.0}
        self.assertEqual(closest_cut_points(differences, 30), [101, 110, 120])


class DialogueTest(support.StopTest):
    def film(self, *lines, **changes):
        config = two_clips()
        config["voice"] = [{"name": f"Line{number}", "text": "text", **line} for number, line in enumerate(lines, 1)]
        return Film(config | changes)

    def line(self, **settings):
        return {"file": recording("line.wav", 0.6), **settings}

    def test_places_lines_in_the_film(self):
        dialogue = prepare_dialogue(self.film(self.line(at=0.2), self.line(at=1.2)))
        self.assertEqual(len(dialogue.mix), 2 * SAMPLE_RATE)
        starts = [line.audible_seconds[0] for line in dialogue.lines]
        self.assertAlmostEqual(starts[1] - starts[0], 1, places=3)

    def test_reaches_the_wanted_loudness(self):
        loudness = prepare_dialogue(self.film(self.line(at=0.2), loudness=-23)).loudness
        self.assertAlmostEqual(loudness.integrated, -23, delta=0.3)

    def test_never_exceeds_the_highest_peak(self):
        loudness = prepare_dialogue(self.film(self.line(at=0.2), loudness=-3)).loudness
        self.assertAlmostEqual(loudness.peak, -1.5, delta=0.05)

    def test_a_film_may_have_no_dialogue(self):
        self.assertEqual(prepare_dialogue(self.film()), Dialogue([]))

    def test_explains_every_mistake(self):
        mistakes = [
            ([self.line(at=0, x=1)], "unknown item in voice: x"),
            ([self.line(at=0, text="")], "one of the lines in voice has no text"),
            ([self.line()], "needs either at or pieces"),
            ([self.line(at=0, pieces=[[0, 0.2, 0]])], "needs either at or pieces"),
            ([self.line(at=0, file="missing.wav")], "cannot find the sound file"),
            ([self.line(at=1.8)], "runs past the film"),
            ([self.line(pieces=[[0, 5, 0]])], "outside the recording"),
            ([self.line(pieces=[[0, 0.3, 0], [0.3, 0.6, 0.1]])], "the pieces of Line1 overlap"),
            ([self.line(at=0.2), self.line(at=0.3)], "overlap or are not in time order"),
        ]
        for lines, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, prepare_dialogue, self.film(*lines))


class LipSyncTest(support.unittest.TestCase):
    def test_measures_a_late_line(self):
        sound = syllables(3)
        late = np.roll(sound, round(0.15 * SAMPLE_RATE))
        sync = measure_lip_sync(loudness_curve(late), loudness_curve(sound), 0.4, 2.6, 0)
        self.assertAlmostEqual(sync.late_seconds, 0.15, delta=0.02)
        self.assertIn("late", describe_lip_sync("Line1", sync))

    def test_recognizes_matching_lips(self):
        curve = loudness_curve(syllables(3))
        sync = measure_lip_sync(curve, curve, 0.4, 2.6, 0)
        self.assertEqual(sync.late_seconds, 0)
        self.assertIn("in sync", describe_lip_sync("Line1", sync))

    def test_does_not_guess_when_the_sounds_differ(self):
        sync = measure_lip_sync(loudness_curve(syllables(3)), loudness_curve(syllables(3, seed=9)), 0.4, 2.6, 0)
        self.assertLess(sync.readable_windows, sync.windows / 2)

    def test_finds_no_match_in_an_even_tone(self):
        config = two_clips()
        config["parts"][0]["file"] = support.small_clip("sound.mp4", sound=True)
        line = {"name": "Line1", "text": "text", "file": recording("line.wav", 0.6), "at": 0.1, "lips": True}
        film = Film(config | {"voice": [line]})
        sync = compare_with_clip_sound(film, prepare_dialogue(film).lines[0])
        self.assertIsNone(sync.late_seconds)
        self.assertIn("Watch the lips", describe_lip_sync("Line1", sync))

    def test_asks_for_a_clip_with_sound(self):
        config = two_clips()
        line = {"name": "Line1", "text": "text", "file": recording("line.wav", 0.6), "at": 0.1, "lips": True}
        film = Film(config | {"voice": [line]})
        sync = compare_with_clip_sound(film, prepare_dialogue(film).lines[0])
        self.assertIsNone(sync)
        self.assertIn("no sound of its own", describe_lip_sync("Line1", sync))


class DemoTest(support.unittest.TestCase):
    def timeline(self):
        return support.demo_with_colors() / "EP01/Phase5/edit/film.json"

    def test_joins_the_film(self):
        folder = support.joined_demo() / "EP01/Phase5/film_v01"
        result = json.loads((folder / "join.json").read_text(encoding="utf-8"))
        self.assertEqual(decode_and_count_frames(folder / "Picture.mp4")[0], 300)
        self.assertEqual([seam["notes"] for seam in result["joins"]], [[], []])
        self.assertAlmostEqual(result["dialogue_level"][0], -17.7, delta=0.2)
        self.assertEqual(probe_media(folder / "Preview.mp4")["sound_streams"], 1)
        for name in ("Joins.jpg", "Timeline.csv", "pack.json", "report.md", "Line1_A.wav", "Dialogue.wav"):
            self.assertTrue((folder / name).is_file(), name)

    def test_makes_a_short_draft(self):
        folder = self.timeline().parents[1] / "draft_v01"
        support.run_successfully(support.run_tool("join_film.py", self.timeline(), "--draft", "--from", 5, "--to", 7))
        self.assertEqual(decode_and_count_frames(folder / "Draft.mp4")[0], 60)
        self.assertFalse((folder / "pack.json").exists())

    def test_a_check_writes_nothing(self):
        phase = self.timeline().parents[1]
        before = sorted(phase.iterdir())
        text = support.run_successfully(support.run_tool("join_film.py", self.timeline(), "--check"))
        self.assertIn("Check passed.", text)
        self.assertEqual(sorted(phase.iterdir()), before)

    def test_finds_the_closest_cut_points(self):
        text = support.run_successfully(support.run_tool("join_film.py", self.timeline(), "--seams"))
        self.assertIn("Opening to S01: change of scene", text)
        self.assertRegex(text, r"S01 to S02: now at 6\.000 s, difference [\d.]+\. Closest cut points: ")

    def test_refuses_a_clip_that_changed_after_the_color_match(self):
        film = json.loads(self.timeline().read_text(encoding="utf-8"))
        film["parts"][1]["file"] = "EP01/Phase4/raw/S02_bad.mp4"
        film["parts"][1]["source"] = [0, 4.5]
        changed_film = self.timeline().with_name("changed.json")
        changed_film.write_text(json.dumps(film), encoding="utf-8")
        result = support.run_tool("join_film.py", changed_film, "--check")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("the clip of S01 changed after the color match", result.text)

    def test_prints_a_valid_sample(self):
        text = support.run_successfully(support.run_tool("join_film.py", "--example"))
        sample, _ = json.JSONDecoder().raw_decode(text)
        self.assertIn("parts", sample)
