import json
from types import SimpleNamespace

import numpy as np

import support

from color_match.color_masks import accent_mask, skin_mask
from color_match.color_measuring import average_colors, measure_colors, split_reference
from color_match.color_settings import read_color_settings
from color_match.color_space import hue_angle, join_luma_chroma, protect_highlights, split_luma_chroma, turn_hue
from color_match.grade_solver import (
    choose_target,
    note_covered_patches,
    note_large_changes,
    note_missing_accent,
    solve_accent,
    solve_room_light,
    solve_skin,
)
from color_match.grading import blend_halves, grade_other_scene, match_clip_colors
from shared.ffmpeg import decode_and_count_frames

SKIN, WALL, CLOTH = (0.84, 0.66, 0.55), (0.8, 0.78, 0.72), (0.81, 0.63, 0.33)
ACCENT = {"name": "cloth", "hue": [18, 26, 45, 51], "y": [0.5, 0.55, 0.93, 0.97]}
SETTINGS = {"patches": {"wall": [0, 0, 720, 400]}, "accent": ACCENT, "skin": 0.5, "brightness": 1.0}


def plain_picture(color):
    return np.full((320, 180, 3), color, np.float32)


def room_picture():
    picture = plain_picture(WALL)
    picture[110:160] = SKIN
    picture[180:300] = CLOTH
    return picture


class ColorSpaceTest(support.unittest.TestCase):
    def test_converts_there_and_back(self):
        picture = np.random.default_rng(1).random((20, 20, 3))
        np.testing.assert_allclose(join_luma_chroma(*split_luma_chroma(picture)), picture, atol=1e-12)

    def test_turns_the_hue_by_the_given_angle(self):
        _, blue, red = split_luma_chroma(np.array(SKIN))
        turned = hue_angle(*turn_hue(blue, red, 10, 1))
        self.assertAlmostEqual(turned - hue_angle(blue, red), 10, places=6)

    def test_softens_only_highlights(self):
        softened = protect_highlights(np.array([0.5, 0.88, 1.2, 3]))
        self.assertEqual(softened[:2].tolist(), [0.5, 0.88])
        self.assertTrue(0.88 < softened[2] < softened[3] <= 1)


class MaskTest(support.unittest.TestCase):
    def test_finds_skin_but_not_the_wall(self):
        self.assertGreater(skin_mask(*split_luma_chroma(plain_picture(SKIN))).min(), 0.9)
        self.assertEqual(skin_mask(*split_luma_chroma(plain_picture(WALL))).max(), 0)

    def test_finds_the_accent_only_in_its_rows(self):
        _, blue, red = split_luma_chroma(plain_picture(CLOTH))
        mask = accent_mask(blue, red, ACCENT)
        self.assertEqual(mask[:150].max(), 0)
        self.assertGreater(mask[200:290].min(), 0.9)
        self.assertEqual(mask[312:].max(), 0)


class SettingsTest(support.StopTest):
    def test_film_settings_replace_the_project_settings(self):
        settings = read_color_settings({"reference": "a.mp4@1", "skin": 0})
        self.assertEqual(settings["skin"], 0)
        self.assertNotIn("reference", settings)

    def test_explains_every_mistake(self):
        mistakes = [
            ({"patch": {}}, "unknown item in color_match"),
            ({"patches": {"wall": [0, 0, 800, 100]}}, "within 720x1280"),
            ({"patches": {"wall": [0, 0, 8, 100]}}, "too small"),
            ({"accent": {"name": "cloth"}}, "accent needs name, hue and y"),
            ({"accent": {**ACCENT, "hue": [1, 2, 3, 3]}}, "4 rising numbers"),
        ]
        for settings, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, read_color_settings, settings)


class MeasuringTest(support.unittest.TestCase):
    def test_measures_patch_accent_and_skin(self):
        colors = measure_colors(room_picture(), SETTINGS)
        np.testing.assert_allclose(colors["patch:wall"], WALL, atol=1e-6)
        self.assertAlmostEqual(colors["skin"][0], split_luma_chroma(np.array(SKIN))[0], places=4)
        self.assertFalse(np.isnan(colors["accent"]).any())

    def test_marks_missing_colors(self):
        colors = measure_colors(plain_picture(WALL), SETTINGS)
        self.assertTrue(np.isnan(colors["accent"]).all() and np.isnan(colors["skin"]).all())

    def test_averages_only_known_colors(self):
        self.assertEqual(average_colors([{"skin": [np.nan]}, {"skin": [0.4]}])["skin"].tolist(), [0.4])

    def test_reads_the_second_of_a_reference(self):
        self.assertEqual(split_reference("clip.mp4@2.5"), ("clip.mp4", 2.5))
        self.assertEqual(split_reference("still.png"), ("still.png", 0.0))


class GradingTest(support.unittest.TestCase):
    def test_a_solved_grade_restores_the_color(self):
        tinted = room_picture() * np.array([0.93, 0.96, 1.02], np.float32)
        target, colors = measure_colors(room_picture(), SETTINGS), measure_colors(tinted, SETTINGS)
        half = {"room": solve_room_light(target, colors, SETTINGS)}
        graded = match_clip_colors(tinted, 0.5, [half, half], SETTINGS)
        np.testing.assert_allclose(graded, room_picture(), atol=0.002)

    def test_moves_from_the_first_half_to_the_second(self):
        halves = [{"room": [1.0, 1, 1]}, {"room": [2.0, 2, 2]}]
        blended = [float(blend_halves(halves, "room", progress)[0]) for progress in (0, 0.25, 0.5, 0.75, 1)]
        self.assertEqual(blended, [1, 1, 1.5, 2, 2])

    def test_limits_changes_to_accent_and_skin(self):
        target, colors = {"accent": [40, 0.5], "skin": [0.9]}, {"accent": [20, 0.2], "skin": [0.5]}
        self.assertEqual(solve_accent(target, colors), [12, 1.1])
        self.assertEqual(solve_skin(target, colors, 0.5), [1.05])

    def test_an_empty_tone_changes_nothing(self):
        np.testing.assert_allclose(grade_other_scene(room_picture(), {}), room_picture(), atol=1e-6)

    def test_gamma_changes_brightness_but_not_hue(self):
        picture = plain_picture(SKIN)
        darker = grade_other_scene(picture, {"gamma": 1.2})
        self.assertLess(darker.mean(), picture.mean())
        np.testing.assert_allclose(darker / darker[..., :1], picture / picture[..., :1], atol=1e-5)

    def test_a_box_reaches_skin_that_the_usual_mask_misses(self):
        picture = plain_picture((0.86, 0.66, 0.5))
        without_box = grade_other_scene(picture, {"skin_hue": 8})
        with_box = grade_other_scene(picture, {"skin_hue": 8, "box": [0.2, 0.8, 0.6]})
        changed = abs(with_box - without_box).max(-1) > 0.005
        self.assertTrue(changed[100, 90])
        self.assertFalse(changed[300, 90] or changed[100, 5])


class SolverTest(support.unittest.TestCase):
    def film(self, *lengths):
        parts = [SimpleNamespace(name=f"S{number}", length=length) for number, length in enumerate(lengths, 1)]
        return SimpleNamespace(matched_parts=lambda: parts)

    def test_without_reference_the_longer_clip_counts_more(self):
        film = self.film(300, 100)
        before = {"S1": [{"skin": np.array([0.4])}] * 2, "S2": [{"skin": np.array([0.8])}] * 2}
        self.assertAlmostEqual(choose_target(film, before, None)["skin"][0], 0.5)

    def test_a_reference_wins_unless_a_color_is_missing(self):
        film = self.film(100)
        before = {"S1": [{"skin": np.array([0.4]), "accent": np.array([30.0])}] * 2}
        target = choose_target(film, before, {"skin": np.array([0.6]), "accent": np.array([np.nan])})
        self.assertEqual((target["skin"][0], target["accent"][0]), (0.6, 30))

    def test_warns_about_covered_patches(self):
        part = SimpleNamespace(name="S1")
        steady = [{"patch:wall": np.full(3, 0.8)}] * 5
        covered = [*steady, {"patch:wall": np.full(3, 0.4)}]
        self.assertEqual(note_covered_patches(part, steady, SETTINGS), [])
        self.assertIn("something may cover it", note_covered_patches(part, covered, SETTINGS)[0])

    def test_warns_about_large_changes_and_a_missing_accent(self):
        usual, large = [{"room": [1.1, 1, 1], "accent": [1, 1]}], [{"room": [1.3, 1, 1]}]
        grades = {"S1": usual, "S2": large}
        self.assertEqual([note[:2] for note in note_large_changes(grades)], ["S2"])
        self.assertEqual([note[:2] for note in note_missing_accent(grades, SETTINGS)], ["S2"])


class DemoTest(support.unittest.TestCase):
    def largest_gap(self, measured):
        first, second = [measured[name][0]["patch:wall"] for name in ("S01", "S02")]
        return max(abs(value - other) for value, other in zip(first, second, strict=True))

    def test_brings_the_clips_of_a_film_together(self):
        file = support.demo_with_colors() / "EP01/Phase5/edit/color/color.json"
        result = json.loads(file.read_text(encoding="utf-8"))
        self.assertGreater(self.largest_gap(result["measured"]), 0.04)
        self.assertLess(self.largest_gap(result["after"]), 0.01)
        self.assertNotIn("Opening", result["grade"])

    def test_writes_a_graded_copy_of_one_clip(self):
        clips = support.demo_project() / "EP01/Phase4/raw"
        out = support.SCRATCH / "one_clip"
        reference = f"{clips / 'S01.mp4'}@2"
        support.run_successfully(
            support.run_tool("match_colors.py", clips / "S02.mp4", "--ref", reference, "--apply", "--out", out)
        )
        frames = [decode_and_count_frames(file)[0] for file in (out / "S02_Color.mp4", clips / "S02.mp4")]
        self.assertEqual(frames[0], frames[1])
        self.assertTrue((out / "board.jpg").is_file())

    def test_one_clip_needs_a_reference(self):
        clip = support.demo_project() / "EP01/Phase4/raw/S02.mp4"
        result = support.run_tool("match_colors.py", clip)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("a single clip needs a reference", result.text)
