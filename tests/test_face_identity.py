from types import SimpleNamespace
from unittest import mock

import numpy as np

import support

from face_check.face_identity import (
    NO_REFERENCE_FACE,
    angle_group,
    check_identity,
    compare_with_references,
    largest_reliable_face,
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


def vectors_at_angles(angles):
    return np.c_[np.cos(angles), np.sin(angles)]


def angle_for_similarity(similarity):
    return np.arccos(similarity)


def posed_face(number=0, front=True, turn=0.0, down=0.57, identity=None):
    return SimpleNamespace(
        seconds=number / 24,
        number=number,
        is_front_view=front,
        turn=turn,
        down=down,
        identity=identity,
        identity_similarity=None,
    )


class AngleGroupTest(support.unittest.TestCase):
    def test_sorts_faces_by_head_angle(self):
        self.assertEqual(angle_group(posed_face()), "front")
        self.assertEqual(angle_group(posed_face(front=False, down=0.7)), "looking down")
        self.assertEqual(angle_group(posed_face(front=False, turn=-0.2)), "turned left")
        self.assertEqual(angle_group(posed_face(front=False, turn=0.2)), "turned right")

    def test_compares_with_references_at_the_same_angle(self):
        front = posed_face(identity=np.array([1.0, 0.0]))
        turned = posed_face(front=False, turn=0.3, identity=np.array([0.6, 0.8]))
        face = posed_face(front=False, turn=0.2, identity=np.array([1.0, 0.0]))
        self.assertAlmostEqual(compare_with_references(face, [front, turned]), 0.6)
        self.assertAlmostEqual(compare_with_references(face, [front]), 1.0)
        self.assertIsNone(compare_with_references(posed_face(), [front]))

    def test_takes_the_closest_of_several_references(self):
        references = [posed_face(identity=np.array(vector)) for vector in ([0.0, 1.0], [0.8, 0.6], [0.6, 0.8])]
        self.assertAlmostEqual(compare_with_references(posed_face(identity=np.array([1.0, 0.0])), references), 0.8)


class ReliableFaceTest(support.unittest.TestCase):
    def test_drops_small_and_unsure_faces(self):
        small, unsure = face_row(size=40), face_row(score=0.5)
        self.assertIsNone(largest_reliable_face([small, unsure]))
        self.assertIsNone(largest_reliable_face(np.zeros((0, 15))))

    def test_takes_the_largest_reliable_face(self):
        chosen = largest_reliable_face([face_row(size=100), face_row(size=300, score=0.5), face_row(size=200)])
        self.assertEqual(chosen[2], 200)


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

    def test_reads_rows_and_vectors_from_the_models(self):
        picture = np.zeros((20, 30, 3), np.uint8)
        detector = FakeFaceDetector(lambda _: None)
        self.assertEqual(detect_faces(detector, picture).shape, (0, 15))
        self.assertEqual(detector.size, (30, 20))
        vector = compute_identity_vector(FakeFaceRecognizer(lambda _: [3, 4]), picture, face_row())
        self.assertEqual(vector.tolist(), [0.6, 0.8])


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
        self.assertEqual(identity.drift.drops, [])

    def test_leaves_out_frames_without_a_clear_face(self):
        faces = [posed_face(number) for number in range(1, 5)]

        def small_on_odd_frames(picture):
            return [face_row(size=40 if picture[0, 0, 0] % 2 else 120)]

        identity = self.check(faces, [posed_face(0)], small_on_odd_frames, dict.fromkeys(range(5), 1.0))
        self.assertEqual([face.identity_similarity is None for face in faces], [True, False, True, False])
        self.assertEqual(identity.frames, 2)
        self.assertIsNone(identity.drift)

    def test_skips_when_no_reference_shows_a_clear_face(self):
        def no_face_in_reference(picture):
            return [] if picture[0, 0, 0] == 0 else [face_row()]

        identity = self.check([posed_face(1)], [posed_face(0)], no_face_in_reference, {1: 1.0})
        self.assertEqual(identity.skipped, NO_REFERENCE_FACE)


class IdentityDriftTest(support.unittest.TestCase):
    def drift(self, angles):
        return measure_drift(TIMES, vectors_at_angles(angles))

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

    def test_ignores_a_single_odd_frame(self):
        angles = np.zeros(len(TIMES))
        angles[20] = angle_for_similarity(0.2)
        drift = self.drift(angles)
        self.assertEqual(drift.drops, [])
        self.assertAlmostEqual(drift.lowest, 1.0)
        self.assertAlmostEqual(np.nanmin(drift.to_previous), 0.2, 5)

    def test_needs_enough_frames(self):
        self.assertIsNone(measure_drift(TIMES[:9], vectors_at_angles(np.zeros(9))))
