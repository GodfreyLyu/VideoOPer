import numpy as np

import support

from shared.curve_matching import correlation_by_shift, find_peak
from shared.mouth_opening import (
    fill_short_gaps,
    mouth_opening,
    mouth_opening_per_frame,
    smooth_mouth_opening,
)

WIDTH = 720


def ring(center, width, height, count):
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return (np.array(center) + np.c_[np.cos(angles) * width / 2, np.sin(angles) * height / 2]).tolist()


def face(opening_px=20, eye_distance=80, mouth_points=8, size=200):
    return {
        "box": [100, 100, size, size],
        "le": ring((160, 200), 30, 12, 6),
        "re": ring((160 + eye_distance, 200), 30, 12, 6),
        "mouth": ring((200, 290), 50, opening_px, mouth_points),
    }


def smiling_closed_mouth(raised_px):
    across = np.linspace(175, 225, 6)
    heights = 290 - raised_px * ((across - 200) / 25) ** 2
    middle = [[x, y] for x, y in zip(across[1:-1], heights[1:-1], strict=True)]
    return face() | {"mouth": [[175, heights[0]], *middle, [225, heights[-1]], *middle[::-1]]}


def turned(face_points, degrees):
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return {
        name: value if name == "box" else (np.array(value) @ rotation.T).tolist() for name, value in face_points.items()
    }


class MouthOpeningTest(support.unittest.TestCase):
    def test_divides_the_gap_between_the_lips_by_the_eye_distance(self):
        self.assertAlmostEqual(mouth_opening(face(opening_px=20, eye_distance=80), WIDTH), 0.25)

    def test_reads_any_number_of_lip_points(self):
        for count in (4, 8, 16, 20):
            with self.subTest(count=count):
                self.assertAlmostEqual(mouth_opening(face(mouth_points=count), WIDTH), 0.25)

    def test_measures_across_a_tilted_head(self):
        self.assertAlmostEqual(mouth_opening(turned(face(), 30), WIDTH), 0.25)

    def test_reads_a_closed_smile_as_closed(self):
        self.assertAlmostEqual(mouth_opening(smiling_closed_mouth(3), WIDTH), 0, places=6)
        self.assertAlmostEqual(mouth_opening(turned(smiling_closed_mouth(6), -20), WIDTH), 0, places=6)

    def test_needs_eyes_far_enough_apart_for_the_size_of_the_picture(self):
        self.assertAlmostEqual(mouth_opening(face(eye_distance=20), WIDTH / 2), 1.0)
        self.assertTrue(np.isnan(mouth_opening(face(eye_distance=20), WIDTH * 2)))

    def test_gives_nothing_without_eyes_mouth_or_a_large_enough_face(self):
        without_mouth = face() | {"mouth": []}
        without_eyes = {name: value for name, value in face().items() if name != "le"}
        for missing in (without_mouth, without_eyes, face(eye_distance=5), {}):
            self.assertTrue(np.isnan(mouth_opening(missing, WIDTH)))

    def test_follows_the_largest_face_in_each_frame(self):
        small = face(opening_px=40, size=60)
        frames = [{"faces": [small, face()]}, {"faces": []}, {}]
        np.testing.assert_allclose(mouth_opening_per_frame(frames, WIDTH), [0.25, np.nan, np.nan])


class SmoothingTest(support.unittest.TestCase):
    def test_removes_a_single_spike(self):
        values = np.full(9, 0.2)
        values[4] = 0.9
        np.testing.assert_allclose(smooth_mouth_opening(values), 0.2)

    def test_fills_short_gaps_and_keeps_long_ones(self):
        values = np.linspace(0, 1, 20)
        values[[3, 4]] = np.nan
        values[10:16] = np.nan
        smoothed = smooth_mouth_opening(values)
        self.assertTrue(np.isfinite(smoothed[3:5]).all())
        self.assertTrue(np.isnan(smoothed[10:16]).all())
        self.assertAlmostEqual(smoothed[7], values[7], places=6)

    def test_never_fills_the_edges(self):
        values = np.array([np.nan, 0.2, 0.3, np.nan])
        np.testing.assert_array_equal(np.isnan(fill_short_gaps(values, 3)), [True, False, False, True])


class CurveMatchingTest(support.unittest.TestCase):
    def test_finds_a_shift_between_two_curves_between_steps(self):
        steps = np.arange(200.0)
        curve = np.sin(steps / 7) + np.sin(steps / 3.1)
        later = np.interp(steps - 2.4, steps, curve)
        peak = find_peak(correlation_by_shift(curve, later, 10))
        self.assertAlmostEqual(peak.shift, 2.4, delta=0.15)
        self.assertGreater(peak.height, 0.95)

    def test_names_the_second_highest_peak(self):
        peak = find_peak(np.array([0, 0.7, 0.2, 0.1, 0.4, 0.9, 0.3, 0.1, 0.2, 0]))
        self.assertEqual((round(peak.shift), peak.height, peak.second_height), (0, 0.9, 0.7))

    def test_a_ripple_next_to_the_best_peak_is_not_a_second_peak(self):
        peak = find_peak(np.array([0, 0.1, 0.2, 0.5, 0.8, 0.79, 0.9, 0.5, 0.3, 0.2, 0.1]))
        self.assertTrue(np.isnan(peak.second_height))

    def test_says_when_the_peak_is_at_the_end_of_the_search(self):
        self.assertTrue(find_peak(np.array([0.1, 0.2, 0.3, 0.4, 0.9])).at_search_limit)
        self.assertFalse(find_peak(np.array([0.1, 0.9, 0.3])).at_search_limit)

    def test_skips_missing_values(self):
        curve = np.sin(np.arange(100.0) / 5)
        holes = curve.copy()
        holes[::4] = np.nan
        self.assertAlmostEqual(find_peak(correlation_by_shift(curve, holes, 5)).shift, 0, delta=0.05)
