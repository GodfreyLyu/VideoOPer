import os
from types import SimpleNamespace
from unittest import mock

import numpy as np

import support

from face_check.face_identity import (
    NO_REFERENCE_FACE,
    AngleScore,
    IdentityScores,
    angle_group,
    check_identity,
    compare_with_references,
    row_of_the_lead,
)
from face_check.identity_drift import measure_drift
from face_check.identity_models import (
    MISSING_MODELS,
    compute_identity_vector,
    detect_faces,
    load_identity_models,
)
from face_check.verdicts import judge_drift, judge_identity
from fake_faces import FakeFaceDetector, FakeFaceRecognizer, face_row, fake_identity_models
from shared.project_config import CONFIG

TIMES = np.arange(48) / 24
LEAD_BOX = [260, 320, 200, 240]
PLAUSIBLE_ROW = [100, 100, 200, 200, 160, 170, 240, 170, 200, 210, 170, 250, 230, 250, 0.95]
REAL_MODELS = {"detector": os.environ.get("VIDEOOPER_YUNET"), "recognizer": os.environ.get("VIDEOOPER_SFACE")}


def vectors_at_angles(angles):
    return np.c_[np.cos(angles), np.sin(angles)]


def angle_for_similarity(similarity):
    return np.arccos(similarity)


def posed_face(number=0, front=True, turn=0.0, down=0.57, identity=None):
    return SimpleNamespace(
        seconds=number / 24,
        number=number,
        box=LEAD_BOX,
        is_front_view=front,
        turn=turn,
        down=down,
        identity=identity,
        identity_similarity=None,
        identity_compared_at_angle=False,
    )


class AngleGroupTest(support.unittest.TestCase):
    def test_sorts_faces_by_head_angle(self):
        self.assertEqual(angle_group(posed_face()), "front")
        self.assertEqual(angle_group(posed_face(front=False, down=0.7)), "looking down")
        self.assertEqual(angle_group(posed_face(front=False, turn=-0.2)), "turned left")
        self.assertEqual(angle_group(posed_face(front=False, turn=0.2)), "turned right")

    def test_keeps_slight_turns_apart(self):
        self.assertEqual(angle_group(posed_face(front=False, turn=0.04)), "nearly front")
        self.assertEqual(angle_group(posed_face(front=False, turn=-0.04)), "nearly front")

    def test_compares_with_references_at_the_same_angle(self):
        front = posed_face(identity=np.array([1.0, 0.0]))
        turned = posed_face(front=False, turn=0.3, identity=np.array([0.6, 0.8]))
        face = posed_face(front=False, turn=0.2, identity=np.array([1.0, 0.0]))
        self.assertAlmostEqual(compare_with_references(face, [front, turned]), 0.6)
        self.assertAlmostEqual(compare_with_references(face, [front]), 1.0)

    def test_takes_the_closest_of_several_references(self):
        references = [posed_face(identity=np.array(vector)) for vector in ([0.0, 1.0], [0.8, 0.6], [0.6, 0.8])]
        self.assertAlmostEqual(compare_with_references(posed_face(identity=np.array([1.0, 0.0])), references), 0.8)


class LeadFaceTest(support.unittest.TestCase):
    def test_drops_small_and_unsure_faces(self):
        small, unsure = face_row(size=40), face_row(score=0.5)
        self.assertIsNone(row_of_the_lead([small, unsure], LEAD_BOX))
        self.assertIsNone(row_of_the_lead(np.zeros((0, 15)), LEAD_BOX))

    def test_takes_the_face_in_the_lead_box_and_not_the_largest(self):
        co_star = face_row(size=400, left=500, top=200)
        lead = face_row(size=200)
        self.assertEqual(row_of_the_lead([co_star, lead], LEAD_BOX)[0], 260)

    def test_takes_no_face_away_from_the_lead_box(self):
        self.assertIsNone(row_of_the_lead([face_row(size=400, left=500, top=200)], LEAD_BOX))


class IdentityModelTest(support.TemporaryFolderTest, support.StopTest):
    def test_skips_without_models(self):
        self.assertIsNone(load_identity_models())
        identity = check_identity([posed_face()], [posed_face()], are_images=False)
        self.assertEqual(identity.skipped, MISSING_MODELS)
        self.assertIn("face_recognition_sface", MISSING_MODELS)
        self.assertEqual(judge_identity(identity), [])

    def test_stops_when_a_named_model_is_missing(self):
        settings = {"detector": str(self.folder / "missing.onnx"), "recognizer": str(self.folder / "missing.onnx")}
        with mock.patch.dict(CONFIG["face"]["identity"], settings):
            self.assert_stops("cannot find the face model", load_identity_models)

    def test_stops_when_a_model_is_broken(self):
        broken = self.folder / "broken.onnx"
        broken.write_text("not a model", encoding="utf-8")
        with mock.patch.dict(CONFIG["face"]["identity"], {"detector": str(broken), "recognizer": str(broken)}):
            self.assert_stops("cannot load the face model", load_identity_models)

    def test_reads_rows_and_vectors_from_the_models(self):
        picture = np.zeros((20, 30, 3), np.uint8)
        detector = FakeFaceDetector(lambda _: None)
        self.assertEqual(detect_faces(detector, picture).shape, (0, 15))
        self.assertEqual(detector.size, (30, 20))
        vector = compute_identity_vector(FakeFaceRecognizer(lambda _: [3, 4]), picture, face_row())
        self.assertEqual(vector.tolist(), [0.6, 0.8])


@support.unittest.skipUnless(all(REAL_MODELS.values()), "set VIDEOOPER_YUNET and VIDEOOPER_SFACE to the ONNX files")
class RealModelTest(support.TemporaryFolderTest):
    def test_runs_yunet_and_sface(self):
        with mock.patch.dict(CONFIG["face"]["identity"], REAL_MODELS):
            models = load_identity_models()
        frame = np.random.default_rng(2).integers(0, 255, (640, 480, 3), dtype=np.uint8)
        self.assertEqual(detect_faces(models.detector, frame).shape[1], 15)
        vector = compute_identity_vector(models.recognizer, frame, np.array(PLAUSIBLE_ROW, np.float32))
        self.assertEqual(vector.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, 5)


def numbered_picture(face):
    return np.full((4, 4, 3), face.number, np.uint8)


def vector_for_number(similarities):
    return lambda picture: vectors_at_angles(angle_for_similarity(similarities[int(picture[0, 0, 0])]))[0]


class CheckIdentityTest(support.TemporaryFolderTest):
    def check(self, faces, references, find_rows, similarities):
        with (
            fake_identity_models(self.folder, find_rows, vector_for_number(similarities)),
            mock.patch("face_check.face_identity.read_whole_picture", numbered_picture),
        ):
            return check_identity(faces, references, are_images=False)

    def test_scores_every_face_and_follows_it_over_time(self):
        faces = [posed_face(number) for number in range(1, 13)]
        similarities = {0: 1.0, **{number: 0.9 for number in range(1, 13)}}
        identity = self.check(faces, [posed_face(0)], lambda _: [face_row()], similarities)
        self.assertEqual(identity.frames, 12)
        self.assertAlmostEqual(identity.similarity, 0.9, 5)
        self.assertEqual(list(identity.by_angle), ["front"])
        self.assertTrue(identity.by_angle["front"].has_references)
        self.assertEqual(identity.drift.drops, [])

    def test_leaves_out_frames_without_a_clear_face(self):
        faces = [posed_face(number) for number in range(1, 5)]

        def small_on_odd_frames(picture):
            return [face_row(size=40 if picture[0, 0, 0] % 2 else 200)]

        identity = self.check(faces, [posed_face(0)], small_on_odd_frames, dict.fromkeys(range(5), 1.0))
        self.assertEqual([face.identity_similarity is None for face in faces], [True, False, True, False])
        self.assertEqual(identity.frames, 2)
        self.assertEqual(len(identity.drift.to_start), 2)
        self.assertIsNone(identity.drift.decline)

    def test_does_not_judge_an_angle_without_references(self):
        faces = [posed_face(number, front=False, turn=0.3) for number in range(1, 5)]
        identity = self.check(
            faces, [posed_face(0)], lambda _: [face_row()], {0: 1.0, **dict.fromkeys(range(1, 5), 0.2)}
        )
        self.assertEqual(identity.by_angle["turned right"].has_references, False)
        self.assertFalse(any(face.identity_compared_at_angle for face in faces))
        self.assertEqual(judge_identity(identity), [])

    def test_sums_up_only_angles_with_references(self):
        front = [posed_face(number) for number in range(1, 5)]
        turned = [posed_face(number, front=False, turn=0.3) for number in range(5, 13)]
        similarities = {0: 1.0, **dict.fromkeys(range(1, 5), 0.9), **dict.fromkeys(range(5, 13), 0.2)}
        identity = self.check(front + turned, [posed_face(0)], lambda _: [face_row()], similarities)
        self.assertAlmostEqual(identity.similarity, 0.9, 5)
        self.assertEqual(identity.frames, 12)

    def test_skips_when_no_reference_shows_a_clear_face(self):
        def no_face_in_reference(picture):
            return [] if picture[0, 0, 0] == 0 else [face_row()]

        identity = self.check([posed_face(1)], [posed_face(0)], no_face_in_reference, {1: 1.0})
        self.assertEqual(identity.skipped, NO_REFERENCE_FACE)


class IdentityVerdictTest(support.unittest.TestCase):
    def test_judges_only_angles_with_references(self):
        by_angle = {"front": AngleScore(5, 0.2, True), "turned left": AngleScore(5, 0.2, False)}
        notes = judge_identity(IdentityScores(frames=10, similarity=0.2, by_angle=by_angle))
        self.assertEqual(len(notes), 1)
        self.assertIn("front views score 0.20", notes[0])


class IdentityDriftTest(support.unittest.TestCase):
    def drift(self, angles, groups=None):
        return measure_drift(TIMES, vectors_at_angles(angles), groups or ["front"] * len(TIMES))

    def test_finds_nothing_in_a_steady_face(self):
        noise = np.random.default_rng(1).normal(0, 0.05, len(TIMES))
        drift = self.drift(noise)
        self.assertEqual(drift.drops, [])
        self.assertLess(drift.decline, 0.02)
        self.assertEqual(judge_drift(drift), [])

    def test_finds_a_sustained_decline(self):
        drift = self.drift(np.linspace(0, angle_for_similarity(0.6), len(TIMES)))
        self.assertEqual(drift.drops, [])
        self.assertGreater(drift.decline, 0.3)
        self.assertIn("drifts away", " ".join(judge_drift(drift)))

    def test_finds_a_sudden_drop(self):
        angles = np.where(np.arange(len(TIMES)) < 24, 0, angle_for_similarity(0.6))
        drift = self.drift(angles)
        self.assertEqual(len(drift.drops), 1)
        seconds, size = drift.drops[0]
        self.assertAlmostEqual(seconds, 1.0)
        self.assertAlmostEqual(size, 0.4, 5)
        self.assertLess(drift.decline, 0.01)
        self.assertIn("changes suddenly at 1.00 s", " ".join(judge_drift(drift)))

    def test_does_not_mistake_a_head_turn_for_a_change_of_face(self):
        is_turned = np.arange(len(TIMES)) >= 24
        angles = np.where(is_turned, angle_for_similarity(0.6), 0)
        drift = self.drift(angles, ["turned left" if turned else "front" for turned in is_turned])
        self.assertEqual(drift.drops, [])
        self.assertAlmostEqual(drift.decline, 0.0)
        self.assertEqual(judge_drift(drift), [])

    def slow_decline_seen_at(self, groups):
        times = np.arange(len(groups)) / 24
        return measure_drift(times, vectors_at_angles(np.linspace(0, angle_for_similarity(0.55), len(groups))), groups)

    def test_finds_a_decline_when_the_head_turns_at_the_end(self):
        drift = self.slow_decline_seen_at(["front"] * 72 + ["turned right"] * 24)
        self.assertEqual(drift.drops, [])
        self.assertGreater(drift.decline, 0.2)
        self.assertIn("drifts away", " ".join(judge_drift(drift)))

    def test_does_not_take_turning_back_for_a_sudden_change(self):
        drift = self.slow_decline_seen_at(["front"] * 48 + ["turned right"] * 24 + ["front"] * 24)
        self.assertEqual(drift.drops, [])
        self.assertGreater(drift.decline, 0.4)
        self.assertNotIn("changes suddenly", " ".join(judge_drift(drift)))

    def test_ignores_a_single_odd_frame(self):
        angles = np.zeros(len(TIMES))
        angles[20] = angle_for_similarity(0.2)
        drift = self.drift(angles)
        self.assertEqual(drift.drops, [])
        self.assertAlmostEqual(drift.lowest_similarity_to_start, 1.0)
        self.assertAlmostEqual(np.nanmin(drift.to_previous), 0.2, 5)

    def test_draws_curves_but_does_not_judge_few_frames(self):
        drift = measure_drift(TIMES[:9], vectors_at_angles(np.linspace(0, 1, 9)), ["front"] * 9)
        self.assertEqual(len(drift.to_start), 9)
        self.assertIsNone(drift.decline)
        self.assertEqual(judge_drift(drift), [])
        self.assertIsNone(measure_drift([], np.zeros((0, 2)), []))
