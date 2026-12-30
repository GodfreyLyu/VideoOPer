from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import support

from face_check.aligned_face import SIZE
from face_check.skin_texture import SkinCheck, compare_skin, forehead_area
from face_check.source_footage import SourceFootage, choose_source_interval, spread_out
from face_check.verdicts import judge_skin

OUTLINE = np.array([[20, 20], [204, 20], [204, 210], [20, 210]], float)
LIPS = np.array([[92, 160], [132, 160]], float)
BROWS = np.array([[70, 80], [100, 76], [124, 76], [154, 80]], float)


def skin_picture(fine_detail):
    rng = np.random.default_rng(5)
    broad = cv2.GaussianBlur(rng.normal(0, 30, (SIZE, SIZE)).astype(np.float32), (0, 0), 6)
    fine = rng.normal(0, fine_detail, (SIZE, SIZE)).astype(np.float32)
    gray = np.clip(150 + broad + fine, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def skin_face(fine_detail, brows=BROWS):
    return SimpleNamespace(picture=skin_picture(fine_detail), outline=OUTLINE, lips=LIPS, brows=brows, turn=0.0)


class SkinTextureTest(support.unittest.TestCase):
    def test_gives_one_for_the_same_picture(self):
        ratios = compare_skin(skin_face(6), skin_face(6))
        self.assertAlmostEqual(ratios["cheeks"], 1.0)
        self.assertAlmostEqual(ratios["forehead"], 1.0)

    def test_finds_smoother_skin_than_the_source(self):
        ratios = compare_skin(skin_face(1), skin_face(8))
        self.assertLess(ratios["cheeks"], 0.6)
        self.assertLess(ratios["forehead"], 0.6)

    def test_finds_more_texture_than_the_source(self):
        ratios = compare_skin(skin_face(12), skin_face(4))
        self.assertGreater(ratios["cheeks"], 1.6)
        self.assertGreater(ratios["forehead"], 1.6)

    def test_needs_eyebrows_for_the_forehead(self):
        without_brows = skin_face(6, brows=np.zeros((0, 2)))
        self.assertIsNone(compare_skin(without_brows, skin_face(6))["forehead"])
        self.assertFalse(forehead_area(np.zeros((0, 2))).any())

    def test_places_the_forehead_above_the_eyebrows(self):
        rows = np.flatnonzero(forehead_area(BROWS).any(1))
        self.assertEqual((rows.min(), rows.max()), (45, 71))


class SkinVerdictTest(support.unittest.TestCase):
    def judge(self, *ratios):
        comparisons = [(None, None, {"cheeks": ratio, "forehead": None}) for ratio in ratios]
        return " ".join(judge_skin(SkinCheck(None, comparisons)))

    def test_warns_about_waxy_and_wrinkled_skin(self):
        self.assertIn("waxy or plastic", self.judge(0.4, 0.5, 0.45))
        self.assertIn("extra wrinkles", self.judge(2.0, 1.9, 2.2))
        self.assertEqual(self.judge(0.9, 1.1, 1.0), "")

    def test_needs_a_few_frames(self):
        self.assertEqual(self.judge(0.3, 0.3), "")
        self.assertEqual(judge_skin(None), [])


class SourceFootageTest(support.StopTest):
    def test_stretches_the_source_range_over_the_clip(self):
        source = SourceFootage(Path("source.mov"), (10, 14), 5.0)
        self.assertEqual(source.time_for(0), 10)
        self.assertEqual(source.time_for(2.5), 12)
        self.assertEqual(source.time_for(5), 14)

    def test_chooses_the_source_range(self):
        self.assertEqual(choose_source_interval(37, 44, 60, 6.5), (37, 44))
        self.assertEqual(choose_source_interval(None, None, 6.2, 6.0), (0, 6.2))
        self.assert_stops("too far apart", choose_source_interval, None, None, 60, 6.0)
        self.assert_stops("so 50 to 70 is not valid", choose_source_interval, 50, 70, 60, 6.0)

    def test_spreads_the_compared_frames_over_the_clip(self):
        self.assertEqual(spread_out(list(range(100)), 5), [0, 25, 50, 74, 99])
        self.assertEqual(spread_out([1, 2], 24), [1, 2])
