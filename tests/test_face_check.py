import contextlib
import io
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np

import support

from face_check import command_line
from face_check.aligned_face import SIZE, AlignedFace, FacePlacement, measure_cheek_lines
from face_check.angle_bank import parse_bank_ranges, pick_different_angles
from face_check.face_finder import choose_frame_rate, choose_interval, find_faces
from face_check.frame_choice import MOST_FRAMES, choose_frames
from face_check.likeness import find_closest_angle
from face_check.verdicts import is_doubtful, judge_clip, judge_image, judge_images, summarize_faces
from fake_faces import draw_portrait, face_landmarks, face_row, fake_features, fake_identity_models, fake_landmarks
from shared.project_config import CONFIG

LIKE_THE_PORTRAIT, UNLIKE_THE_PORTRAIT = (1, 0), (0.8, 0.6)


def scored_face(
    seconds=0.0,
    similarity=0.97,
    front=True,
    speaking=False,
    lines=1.0,
    same_angle=None,
    turn=0.0,
    identity=None,
    at_angle=True,
):
    return SimpleNamespace(
        seconds=seconds,
        path=SimpleNamespace(name="face.png"),
        similarity=similarity,
        is_front_view=front,
        is_speaking=speaking,
        mouth_opening=0.2 if speaking else 0.0,
        cheek_lines=lines,
        same_angle_similarity=same_angle,
        identity_similarity=identity,
        identity_compared_at_angle=identity is not None and at_angle,
        turn=turn,
        down=0.57,
        eye_distance=0.86,
    )


class AlignedFaceTest(support.TemporaryFolderTest):
    def align(self, **changes):
        return AlignedFace(draw_portrait(self.folder / "face.png"), face_landmarks(**changes))

    def test_moves_eyes_and_mouth_to_fixed_places(self):
        placement = FacePlacement(face_landmarks())
        self.assertEqual(placement.move_points([[360, 400], [360, 500]]).round(3).tolist(), [[112, 92], [112, 160]])
        self.assertEqual(self.align().picture.shape, (SIZE, SIZE, 3))

    def test_recognizes_front_views(self):
        self.assertTrue(self.align().is_front_view)
        self.assertFalse(self.align(turn=0.2).is_front_view)
        self.assertFalse(self.align(down=0.7).is_front_view)
        self.assertFalse(self.align(eye_distance=0.6).is_front_view)

    def test_recognizes_an_open_mouth(self):
        self.assertFalse(self.align(mouth_opening=0.02).is_speaking)
        self.assertTrue(self.align(mouth_opening=0.2).is_speaking)

    def test_measures_dark_lines_on_the_cheeks(self):
        outline = np.array([[20, 20], [204, 20], [204, 210], [20, 210]], float)
        lips = np.array([[92, 160], [132, 160]], float)
        smooth = np.full((SIZE, SIZE, 3), 150, np.uint8)
        lined = smooth.copy()
        lined[130:175, 60:64] = 90
        lined[130:175, 160:164] = 90
        self.assertLess(measure_cheek_lines(smooth, outline, lips, 0), 0.1)
        self.assertGreater(measure_cheek_lines(lined, outline, lips, 0), 5)


class FindFacesTest(support.TemporaryFolderTest, support.StopTest):
    def test_skips_missing_unsure_and_small_faces(self):
        small = {**face_landmarks(), "box": [0, 0, 30, 30]}
        found = [face_landmarks(), {}, face_landmarks(confidence=0.2), small]
        portrait = draw_portrait(self.folder / "face.png")
        with fake_landmarks(lambda number, _: found[number]):
            faces = find_faces([portrait] * 4, [0, 1, 2, 3])
        self.assertEqual([face.seconds for face in faces], [0])

    def test_reads_at_most_300_frames(self):
        self.assertEqual(choose_frame_rate(24, 5), 24)
        self.assertEqual(choose_frame_rate(60, 5), 20)
        self.assertEqual(choose_frame_rate(24, 60), 5)

    def test_checks_the_interval(self):
        self.assertEqual(choose_interval(None, 99, 6.0), (0, 6.0))
        self.assert_stops("3 to 2 is not valid", choose_interval, 3, 2, 6.0)


class FrameChoiceTest(support.unittest.TestCase):
    def test_shows_speech_turning_and_the_least_similar_face(self):
        faces = [scored_face(seconds=number * 0.25) for number in range(40)]
        faces[8] = scored_face(seconds=2, speaking=True, lines=3.5)
        faces[20] = scored_face(seconds=5, front=False, turn=0.4)
        faces[33] = scored_face(seconds=8.25, similarity=0.7)
        chosen = {face.seconds: reasons for face, reasons in choose_frames(faces)}
        self.assertEqual(chosen[2], {"speaking", "cheek lines"})
        self.assertEqual(chosen[5], {"turning"})
        self.assertEqual(chosen[8.25], {"least alike"})

    def test_shows_the_face_least_like_the_references_by_sface(self):
        faces = [scored_face(seconds=number * 0.25, identity=0.7) for number in range(40)]
        faces[10] = scored_face(seconds=2.5, similarity=0.6, identity=0.7)
        faces[30] = scored_face(seconds=7.5, similarity=0.99, identity=0.3)
        faces[20] = scored_face(seconds=5, identity=0.1, at_angle=False)
        least_alike = [face.seconds for face, reasons in choose_frames(faces) if "least alike" in reasons]
        self.assertEqual(least_alike, [7.5])

    def test_fills_the_sheet_in_time_order(self):
        chosen = choose_frames([scored_face(seconds=number * 0.25) for number in range(40)])
        times = [face.seconds for face, _ in chosen]
        self.assertEqual(len(times), MOST_FRAMES)
        self.assertEqual(times, sorted(times))


class VerdictTest(support.unittest.TestCase):
    def judge(self, *faces):
        return " ".join(judge_clip(summarize_faces(faces)))

    def test_accepts_the_same_person(self):
        self.assertEqual(self.judge(*[scored_face(similarity=0.96)] * 5), "")

    def test_warns_about_another_face(self):
        self.assertIn("may have changed", self.judge(*[scored_face(similarity=0.85)] * 5))
        self.assertIn("borderline", self.judge(*[scored_face(similarity=0.92)] * 5))

    def test_does_not_judge_too_few_front_views(self):
        self.assertEqual(self.judge(*[scored_face(similarity=0.5)] * 2), "")

    def test_warns_about_another_style_from_the_side(self):
        self.assertIn("side views", self.judge(*[scored_face(front=False, same_angle=0.7)] * 4))

    def test_warns_about_deep_lines_while_speaking(self):
        self.assertIn("cheek lines while speaking", self.judge(*[scored_face(speaking=True, lines=4)] * 4))
        self.assertEqual(self.judge(*[scored_face(speaking=False, lines=4)] * 4), "")

    def test_judges_single_images(self):
        self.assertEqual(judge_image(scored_face(similarity=0.95)), "looks like the same person")
        self.assertEqual(judge_image(scored_face(similarity=0.92)), "borderline, look closely")
        self.assertEqual(judge_image(scored_face(similarity=0.85, lines=4)), "may be another face, deep cheek lines")
        self.assertEqual(judge_image(scored_face(front=False)), "not a front view, judge by eye")
        self.assertEqual(len(judge_images([scored_face(similarity=0.95), scored_face(similarity=0.85)])), 1)

    def test_judges_images_by_sface_first(self):
        verdict = judge_image(scored_face(similarity=0.95, identity=0.2))
        self.assertEqual(verdict, "SFace sees another person; portrait features: looks like the same person")
        verdict = judge_image(scored_face(similarity=0.85, identity=0.7))
        self.assertEqual(verdict, "SFace sees the same person; portrait features: may be another face")
        verdict = judge_image(scored_face(front=False, identity=0.2, at_angle=False))
        self.assertEqual(
            verdict, "SFace has no reference at this angle; portrait features: not a front view, judge by eye"
        )
        faces = [scored_face(similarity=0.85, identity=0.7), scored_face(identity=0.2), scored_face(similarity=0.85)]
        self.assertEqual(len(judge_images(faces)), 2)

    def test_falls_back_to_the_portrait_without_a_reference_at_that_angle(self):
        face = scored_face(similarity=0.2, identity=0.9, at_angle=False)
        self.assertEqual(
            judge_images([face]),
            ["image 0.0, face.png: SFace has no reference at this angle; portrait features: may be another face"],
        )
        self.assertTrue(is_doubtful(face, is_image=False))
        self.assertFalse(is_doubtful(scored_face(similarity=0.2, identity=0.9), is_image=False))


class AngleBankTest(support.unittest.TestCase):
    def test_reads_ranges_from_the_command(self):
        self.assertEqual(parse_bank_ranges("4.3,7.4,12;20,30,24"), [(4.3, 7.4, 12), (20, 30, 24)])

    def test_picks_different_angles(self):
        faces = [SimpleNamespace(pose=np.array([value, 0, 0, 0])) for value in (0, 0.1, 0.2, 5, -5)]
        picked = pick_different_angles(faces, 3)
        self.assertEqual([face.pose[0] for face in picked], [0.1, 5, -5])

    def test_compares_only_with_the_same_angle(self):
        face = SimpleNamespace(pose=np.zeros(4))
        near, far = SimpleNamespace(pose=np.full(4, 0.2)), SimpleNamespace(pose=np.full(4, 9.0))
        features = np.array([[0.6, 0.8], [1.0, 0.0]])
        closest, similarity = find_closest_angle(face, np.array([1.0, 0.0]), [near, far], features)
        self.assertIs(closest, near)
        self.assertAlmostEqual(similarity, 0.6)
        self.assertEqual(find_closest_angle(face, features[0], [far], features[1:]), (far, None))
        self.assertEqual(find_closest_angle(face, features[0], [], features[:0]), (None, None))


def vector_by_picture_height(picture):
    return [1.0, 0.0] if picture.shape[0] > 200 else [0.2, 0.98]


class CommandTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.portrait = draw_portrait(self.folder / "portrait.png")
        self.face_config = {"refs": [str(self.portrait)], "bank": None}
        self.out = self.folder / "out"

    def run_command(self, *arguments):
        with (
            mock.patch.dict(CONFIG["face"], self.face_config),
            mock.patch.object(sys, "argv", ["check_face.py", *map(str, arguments)]),
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            command_line.run()
        return printed.getvalue()

    def read_result(self):
        self.assertTrue((self.out / "sheet.jpg").is_file())
        return json.loads((self.out / "face.json").read_text(encoding="utf-8"))

    def test_checks_images(self):
        image = draw_portrait(self.folder / "new.png")
        with fake_landmarks(lambda *_: face_landmarks()), fake_features([UNLIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]):
            report = self.run_command(image, "--out", self.out)
        self.assertIn("may be another face", report)
        self.assertEqual(self.read_result()["per_frame"][0]["sim"], 0.8)

    def test_checks_a_clip_with_speech(self):
        clip = support.PROJECT_FOLDER / support.small_clip()

        def speak_in_the_second_half(number, _):
            return face_landmarks(mouth_opening=0.2 if number >= 24 else 0)

        with fake_landmarks(speak_in_the_second_half), fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]):
            report = self.run_command(clip, "--out", self.out)
        result = self.read_result()
        self.assertEqual((result["frames"], result["faces"], result["speaking_frames"]), (48, 48, 24))
        self.assertEqual(result["front_similarity"], 1)
        self.assertIn("24 of them speaking", report)
        self.assertIn("Identity check skipped", report)
        self.assertIn("Skin texture not compared", report)
        self.assertEqual((result["identity"]["skipped"][:22], result["skin"]), ("Identity check skipped", None))

    def test_follows_the_identity_with_face_models(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        with (
            fake_landmarks(lambda *_: face_landmarks()),
            fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]),
            fake_identity_models(self.folder, lambda _: [face_row()], lambda _: [0.6, 0.8]),
        ):
            report = self.run_command(clip, "--out", self.out)
        identity = self.read_result()["identity"]
        self.assertEqual((identity["frames"], identity["similarity"]), (48, 1))
        self.assertEqual((identity["drift"]["drops"], len(identity["drift"]["to_start"])), ([], 48))
        self.assertEqual(identity["by_angle"], {"front": {"frames": 48, "similarity": 1, "has_references": True}})
        self.assertIn(
            "| Identity against the references, SFace | 1.00 (48 frames at angles with references), front 1.00", report
        )
        self.assertIn("Identity over time", report)
        self.assertEqual(self.read_result()["per_frame"][0]["id"], 1)

    def test_puts_sface_before_the_portrait_features(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        with (
            fake_landmarks(lambda *_: face_landmarks()),
            fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]),
            fake_identity_models(self.folder, lambda _: [face_row()], vector_by_picture_height),
        ):
            report = self.run_command(clip, "--out", self.out)
        notes = self.read_result()["notes"]
        self.assertTrue(notes[0].startswith("front views score 0.20 against the references with SFace"))
        self.assertLess(report.index("| Identity against"), report.index("| Front views against the portrait"))
        self.assertEqual([face["t"] for face in self.read_result()["sheet"] if "least alike" in face["why"]], [0.0])

    def test_shows_sface_for_images(self):
        image = draw_portrait(self.folder / "new.png")
        with (
            fake_landmarks(lambda *_: face_landmarks()),
            fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]),
            fake_identity_models(self.folder, lambda _: [face_row()], lambda _: [0.6, 0.8]),
        ):
            report = self.run_command(image, "--out", self.out)
        self.assertIn("| No. | File | Similarity to the portrait | Identity, SFace | Verdict |", report)
        self.assertIn("| 1 | new.png | 1.00 | 1.00 | SFace sees the same person; portrait features: looks like", report)

    def test_compares_the_skin_with_the_source(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        with fake_landmarks(lambda *_: face_landmarks()), fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]):
            report = self.run_command(clip, "--out", self.out, "--source", clip, "--source-from", 0, "--source-to", 2)
        skin = self.read_result()["skin"]
        self.assertEqual(skin["source_interval_s"], [0, 2])
        same = {"frames": 24, "combined": 1, "detail": 1, "fine_share": 1}
        self.assertEqual(skin["by_area"], {"cheeks": same, "forehead": same})
        self.assertEqual(skin["per_frame"][1]["cheeks"], {"combined": 1, "detail": 1, "fine_share": 1})
        self.assertEqual(skin["per_frame"][1]["t"], skin["per_frame"][1]["source_t"])
        self.assertIn("| Skin texture against the source at the same moments | cheeks 1.00 (24 frames)", report)

    def test_finds_the_source_frame_in_a_stretched_range(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        source = support.PROJECT_FOLDER / support.small_clip("long.mp4", seconds=5)
        with fake_landmarks(lambda *_: face_landmarks()), fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]):
            self.run_command(clip, "--out", self.out, "--source", source, "--source-from", 1, "--source-to", 5)
        pairs = self.read_result()["skin"]["per_frame"]
        self.assertEqual(len(pairs), 24)
        for pair in pairs:
            self.assertAlmostEqual(pair["source_t"], 1 + 2 * pair["t"], delta=0.03)

    def test_says_when_the_source_shows_no_face(self):
        clip = support.PROJECT_FOLDER / support.small_clip()

        def no_face_in_the_source(_, file):
            return {} if "source" in file.parts else face_landmarks()

        with fake_landmarks(no_face_in_the_source), fake_features([LIKE_THE_PORTRAIT, LIKE_THE_PORTRAIT]):
            report = self.run_command(clip, "--out", self.out, "--source", clip)
        self.assertIn("no face found in the source at those moments", report)

    def test_checks_the_source_options(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assert_stops("need --source", self.run_command, clip, "--source-from", 1)
        self.assert_stops("only works with a video", self.run_command, self.portrait, "--source", clip)
        self.assert_stops("cannot find the source", self.run_command, clip, "--source", self.folder / "missing.mp4")
        long_source = support.PROJECT_FOLDER / support.small_clip("long.mp4", seconds=5)
        self.assert_stops("too far apart", self.run_command, clip, "--source", long_source)

    def test_builds_an_angle_bank_once(self):
        clip = support.PROJECT_FOLDER / support.small_clip("large.mp4", size="720x1280")
        self.face_config["bank"] = str(self.folder / "bank")
        with fake_landmarks(lambda number, _: face_landmarks(turn=number / 100)):
            printed = self.run_command(clip, "--make-bank", "0,1,3")
            self.assertIn("3 faces saved", printed)
            self.assertEqual(len(list((self.folder / "bank").glob("*.jpg"))), 3)
            self.assert_stops("will not be overwritten", self.run_command, clip, "--make-bank", "0,1,3")

    def test_stops_without_a_usable_portrait(self):
        self.face_config["refs"] = []
        self.assert_stops("add at least one reference portrait", self.run_command, self.portrait)
        self.face_config["refs"] = ["missing.png"]
        self.assert_stops("cannot find the reference portrait", self.run_command, self.portrait)
        self.face_config["refs"] = [str(self.portrait)]
        with fake_landmarks(lambda _, file: {} if file == self.portrait else face_landmarks()):
            image = draw_portrait(self.folder / "new.png")
            self.assert_stops("no face found in one of the reference portraits", self.run_command, image)

    def test_stops_when_the_clip_shows_no_face(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        with fake_landmarks(lambda *_: {}):
            self.assert_stops("only 0 faces found in 48 frames", self.run_command, clip)

    def test_checks_the_named_files(self):
        clip = support.PROJECT_FOLDER / support.small_clip()
        self.assert_stops("only one video at a time", self.run_command, clip, clip)
        self.assert_stops("cannot find the file", self.run_command, self.folder / "missing.png")


@support.needs_apple_vision
class AppleVisionTest(support.TemporaryFolderTest):
    def test_answers_for_every_image(self):
        from vision.apple_vision import compute_image_features, find_face_landmarks, locate_people

        images = [draw_portrait(self.folder / f"{number}.png") for number in range(3)]
        self.assertEqual([people["faces"] for people in locate_people(images)], [[], [], []])
        self.assertEqual(find_face_landmarks(images), [{}, {}, {}])
        self.assertEqual(len(set(compute_image_features(images))), 1)
