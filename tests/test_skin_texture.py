from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import support

from face_check.aligned_face import SIZE, AlignedFace
from face_check.skin_texture import (
    SkinCheck,
    TextureRatio,
    compare_skin,
    compare_skin_with_source,
    forehead_area,
    have_similar_detail,
)
from face_check.source_footage import SourceFootage, choose_source_interval, spread_out
from face_check.verdicts import judge_skin
from fake_faces import EYES, EYES_TO_MOUTH, face_landmarks, scaled_landmarks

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
    picture = skin_picture(fine_detail)
    return SimpleNamespace(picture=picture, outline=OUTLINE, lips=LIPS, brows=brows, turn=0.0, scale=1.0)


def draw_skin_frame(path, factor):
    rng = np.random.default_rng(4)
    wavelengths, angles, phases = rng.uniform(4, 12, 60) / 68, rng.uniform(0, np.pi, 60), rng.uniform(0, 2 * np.pi, 60)
    rows, columns = np.mgrid[: round(1280 * factor), : round(720 * factor)].astype(np.float32)
    across, down = (columns / factor - EYES[0]) / EYES_TO_MOUTH, (rows / factor - EYES[1]) / EYES_TO_MOUTH
    waves = zip(wavelengths, angles, phases, strict=True)
    texture = sum(np.cos(2 * np.pi * (across * np.cos(a) + down * np.sin(a)) / w + p) for w, a, p in waves)
    gray = np.clip(150 + 3 * texture, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return path


def face_at_size(folder, factor):
    path = draw_skin_frame(folder / f"{factor}.png", factor)
    return AlignedFace(path, scaled_landmarks(face_landmarks(), factor))


class SkinTextureTest(support.unittest.TestCase):
    def test_gives_one_for_the_same_picture(self):
        ratios = compare_skin(skin_face(6), skin_face(6))
        self.assertEqual(ratios["cheeks"], (1.0, 1.0, 1.0))
        self.assertEqual(ratios["forehead"], (1.0, 1.0, 1.0))

    def test_finds_smoother_skin_than_the_source(self):
        ratios = compare_skin(skin_face(1), skin_face(8))
        self.assertLess(ratios["cheeks"].combined, 0.6)
        self.assertLess(ratios["forehead"].combined, 0.6)
        self.assertLess(ratios["cheeks"].detail, 1)
        self.assertLess(ratios["cheeks"].fine_share, 1)

    def test_finds_more_texture_than_the_source(self):
        ratios = compare_skin(skin_face(12), skin_face(4))
        self.assertGreater(ratios["cheeks"].combined, 1.6)
        self.assertGreater(ratios["forehead"].combined, 1.6)

    def test_needs_eyebrows_for_the_forehead(self):
        without_brows = skin_face(6, brows=np.zeros((0, 2)))
        self.assertIsNone(compare_skin(without_brows, skin_face(6))["forehead"])
        self.assertFalse(forehead_area(np.zeros((0, 2))).any())

    def test_places_the_forehead_above_the_eyebrows(self):
        rows = np.flatnonzero(forehead_area(BROWS).any(1))
        self.assertEqual((rows.min(), rows.max()), (45, 71))


class SkinResolutionTest(support.TemporaryFolderTest):
    def assert_same_skin(self, factor, source_factor):
        face, source_face = face_at_size(self.folder, factor), face_at_size(self.folder, source_factor)
        self.assertTrue(have_similar_detail(face, source_face))
        for ratio in compare_skin(face, source_face).values():
            self.assertAlmostEqual(ratio.combined, 1.0, delta=0.1)

    def test_gives_one_for_the_same_skin_at_two_face_sizes(self):
        self.assert_same_skin(0.8, 1.0)
        self.assert_same_skin(0.55, 0.6)

    def test_leaves_out_faces_that_keep_much_less_detail(self):
        face, source_face = face_at_size(self.folder, 0.4), face_at_size(self.folder, 0.6)
        self.assertFalse(have_similar_detail(face, source_face))
        with mock.patch("face_check.skin_texture.pair_with_source_faces", lambda *_: [(face, source_face)]):
            skin = compare_skin_with_source([face], None, (0, 1), self.folder)
        self.assertEqual((skin.comparisons, skin.uneven_pairs), ([], 1))


class SkinVerdictTest(support.unittest.TestCase):
    def judge(self, *ratios):
        textures = [TextureRatio(ratio, ratio, ratio) for ratio in ratios]
        comparisons = [(None, None, {"cheeks": texture, "forehead": None}) for texture in textures]
        return " ".join(judge_skin(SkinCheck(None, comparisons)))

    def test_summarizes_both_measures(self):
        comparisons = [(None, None, {"cheeks": TextureRatio(1.0, 0.5, 2.0), "forehead": None})] * 3
        self.assertEqual(SkinCheck(None, comparisons).ratios_by_area["cheeks"], (3, 1.0, 0.5, 2.0))
        self.assertEqual(SkinCheck(None, comparisons).ratios_by_area["forehead"], (0, None, None, None))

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
        self.assertEqual(source.source_seconds_at(0), 10)
        self.assertEqual(source.source_seconds_at(2.5), 12)
        self.assertEqual(source.source_seconds_at(5), 14)

    def test_chooses_the_source_range(self):
        self.assertEqual(choose_source_interval(37, 44, 60, 6.5), (37, 44))
        self.assertEqual(choose_source_interval(None, None, 6.2, 6.0), (0, 6.2))
        self.assert_stops("too far apart", choose_source_interval, None, None, 60, 6.0)
        self.assert_stops("so 50 to 70 is not valid", choose_source_interval, 50, 70, 60, 6.0)

    def test_spreads_the_compared_frames_over_the_clip(self):
        self.assertEqual(spread_out(list(range(100)), 5), [0, 25, 50, 74, 99])
        self.assertEqual(spread_out([1, 2], 24), [1, 2])
