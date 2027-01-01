import json
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import support

from clip_check.background_match import compare_with_approved
from clip_check.clip_frames import JOINTS, WRISTS, ClipFrames, open_clip, read_half_size_frames
from clip_check.command_line import choose_source_interval, compare_body, describe_input
from clip_check.framing import check_framing, find_black_edges
from clip_check.hand_area import find_hand_area, parse_hand_area
from clip_check.hand_position import compare_hand_position, pair_wrists
from clip_check.hand_timing import compare_hand_timing
from clip_check.mouth_movement import compare_mouth_movement
from clip_check.person_size import compare_person_size
from clip_check.picture_stability import find_flashes, find_freezes, find_jumps, find_pops
from clip_check.report import describe_alignment, describe_lips
from clip_check.suspects import Suspects, flagged_ranges
from shared.ffmpeg import probe_media
from shared.missing_values import missing_values_allowed

FRAME_RATE = 24
SECONDS = 4
WHOLE_PICTURE = (0, 0, 720, 1280)
TIMES = np.arange(0.05, SECONDS, 0.1)
TIMES_OF_FRAMES = (np.arange(SECONDS * FRAME_RATE) + 0.5) / FRAME_RATE


def make_clip(gray, half_size=None, people=None):
    clip = object.__new__(ClipFrames)
    clip.count = len(gray)
    clip.duration = clip.count / FRAME_RATE
    clip.gray = np.asarray(gray, np.float32)
    clip.half_size = half_size
    clip.people = people or [{} for _ in gray]
    clip.joints = np.full((clip.count, len(JOINTS), 2), np.nan)
    return clip


def moving_square(delay=0.0, seconds=SECONDS):
    random = np.random.default_rng(1)
    texture = random.normal(100, 6, (320, 180)).astype(np.float32)
    pictures = []
    for frame in range(round(seconds * FRAME_RATE)):
        time = frame / FRAME_RATE - delay
        left = 70 + 45 * np.sin(2.1 * time) + 12 * np.sin(5.3 * time)
        picture = texture.copy()
        cv2.rectangle(picture, (round(left), 130), (round(left) + 30, 190), 220, -1)
        pictures.append(cv2.GaussianBlur(picture, (0, 0), 1) + random.normal(0, 1, picture.shape))
    return np.stack(pictures)


def person(wrists_right=0, scale=1.0):
    positions = {
        "right_hand_joint": (260, 800),
        "left_hand_joint": (460, 820),
        "right_forearm_joint": (240, 700),
        "left_forearm_joint": (480, 700),
        "right_shoulder_1_joint": (260, 480),
        "left_shoulder_1_joint": (460, 480),
        "neck_1_joint": (360, 440),
        "right_ear_joint": (320, 320),
        "left_ear_joint": (400, 320),
        "right_eye_joint": (340, 300),
        "left_eye_joint": (380, 300),
        "head_joint": (360, 240),
    }
    joints = np.array([positions[name] for name in JOINTS], float)
    joints[WRISTS, 0] += wrists_right
    center = np.array([360, 640])
    return np.repeat(((joints - center) * scale + center)[None], len(TIMES), 0)


def kinds(suspects):
    return [moment["kind"] for moment in suspects.in_time_order()]


class ClipPicturesTest(support.StopTest):
    def setUp(self):
        self.path = support.PROJECT_FOLDER / support.small_clip()

    def test_stops_when_the_interval_holds_no_frames(self):
        empty = open_clip(self.path, (5, 6))
        self.assert_stops("has only 0 frames", read_half_size_frames, empty, mock.Mock())

    def test_names_the_size_that_a_turned_clip_shows(self):
        turned = self.path.with_name("turned.mp4")
        support.turn_clip(self.path, turned, 90)
        described = describe_input(turned, probe_media(turned), SimpleNamespace(count=48))
        self.assertEqual(described["clip_info"]["size"], (160, 90))

    def test_decodes_full_size_pictures_again_when_asked(self):
        video = open_clip(self.path)
        everything = list(video.pictures())
        sent = mock.Mock()
        self.assertEqual(read_half_size_frames(video, sent).shape, (48, 640, 360, 3))
        self.assertEqual(sent.send.call_count, 48)
        again = video.pictures_of_frames({3, 30})
        self.assertEqual(sorted(again), [3, 30])
        for frame, picture in again.items():
            self.assertTrue(np.array_equal(picture, everything[frame]), frame)


class SuspectsTest(support.unittest.TestCase):
    def test_groups_neighboring_flags(self):
        flags = [True, True, False, True, False, True, True]
        self.assertEqual(flagged_ranges(flags, range(7)), [(0, 1), (3, 3), (5, 6)])
        self.assertEqual(flagged_ranges(flags, range(7), shortest=1), [(0, 1), (5, 6)])

    def test_sorts_moments_by_time(self):
        suspects = Suspects()
        suspects.add(2, 3, 2.5, "flash", "", 1, "high")
        suspects.add(-1, 1, 0.5, "jump", "", 1, "high")
        self.assertEqual(kinds(suspects), ["jump", "flash"])
        self.assertEqual(suspects.in_time_order()[0]["from"], 0)


class HandTimingTest(support.unittest.TestCase):
    def compare(self, delay, source_seconds=SECONDS):
        suspects = Suspects()
        source, clip = make_clip(moving_square(seconds=source_seconds)), make_clip(moving_square(delay))
        return compare_hand_timing(source, clip, WHOLE_PICTURE, suspects), suspects

    def test_measures_late_and_early_hands(self):
        for delay, word in ((0.2, "later"), (-0.2, "earlier")):
            result, suspects = self.compare(delay)
            self.assertAlmostEqual(result["median_lag_s"], delay, delta=0.03)
            self.assertEqual(set(kinds(suspects)), {"timing"})
            self.assertIn(word, suspects.moments[0]["text"])

    def test_accepts_the_same_motion(self):
        result, suspects = self.compare(0)
        self.assertEqual(result["median_lag_s"], 0)
        self.assertEqual(suspects.moments, [])

    def test_accepts_the_same_motion_when_the_lengths_differ(self):
        for source_seconds in (SECONDS - 0.5, SECONDS + 0.8):
            with self.subTest(source_seconds=source_seconds):
                result, suspects = self.compare(0, source_seconds)
                self.assertAlmostEqual(result["median_lag_s"], 0, delta=0.01)
                self.assertEqual(suspects.moments, [])

    def test_measures_late_hands_when_the_lengths_differ(self):
        for source_seconds in (SECONDS - 0.5, SECONDS + 0.8):
            with self.subTest(source_seconds=source_seconds):
                result, suspects = self.compare(0.2, source_seconds)
                self.assertAlmostEqual(result["median_lag_s"], 0.2, delta=0.03)
                self.assertIn("later", suspects.moments[0]["text"])


def face_with_mouth(opening):
    if np.isnan(opening):
        return {}
    mouth = [[340, 900], [360, 900 - opening / 2], [380, 900], [360, 900 + opening / 2]]
    return {"faces": [{"box": [300, 700, 150, 150], "le": [[320, 800]], "re": [[400, 800]], "mouth": mouth}]}


def speaking_face(delay=0.0, seed=3, times=TIMES_OF_FRAMES):
    volumes = np.random.default_rng(seed).random(SECONDS * 5 + 2)
    return [face_with_mouth(20 * np.interp((time - delay) * 5, np.arange(len(volumes)), volumes)) for time in times]


class MouthMovementTest(support.unittest.TestCase):
    def compare(self, source_people, clip_people, clip_duration=None):
        source = make_clip(np.zeros((len(source_people), 4, 4)), people=source_people)
        clip = make_clip(np.zeros((len(clip_people), 4, 4)), people=clip_people)
        clip.duration = clip_duration or clip.duration
        suspects = Suspects()
        return compare_mouth_movement(source, clip, suspects), suspects

    def test_accepts_the_same_mouth(self):
        result, suspects = self.compare(speaking_face(), speaking_face())
        self.assertGreater(result["match"], 0.95)
        self.assertAlmostEqual(result["lag_s"], 0, delta=0.01)
        self.assertEqual(suspects.moments, [])
        self.assertIn("match the source by", describe_lips(result))

    def test_compares_a_stretched_clip_at_the_same_moments(self):
        fewer_frames = (np.arange(90) + 0.5) * SECONDS / 90
        result, suspects = self.compare(speaking_face(), speaking_face(times=fewer_frames), clip_duration=SECONDS)
        self.assertGreater(result["match"], 0.95)
        self.assertAlmostEqual(result["lag_s"], 0, delta=0.02)
        self.assertEqual(suspects.moments, [])

    def test_finds_a_late_mouth(self):
        result, suspects = self.compare(speaking_face(), speaking_face(delay=0.2))
        self.assertAlmostEqual(result["lag_s"], 0.2, delta=0.03)
        self.assertEqual(kinds(suspects), ["lips"])
        self.assertIn("0.20 s late against the source", suspects.moments[0]["text"])

    def test_says_when_the_lag_reaches_the_end_of_the_search(self):
        def slowly_speaking(delay):
            return [face_with_mouth(10 + 8 * np.sin(2 * np.pi * 0.3 * (time - delay))) for time in TIMES_OF_FRAMES]

        result, suspects = self.compare(slowly_speaking(0), slowly_speaking(0.7))
        self.assertTrue(result["lag_at_search_limit"])
        self.assertIn("0.50 s or more late", suspects.moments[0]["text"])
        self.assertIn("0.50 s or more late", describe_lips(result))

    def test_finds_a_mouth_that_moves_differently(self):
        result, suspects = self.compare(speaking_face(), speaking_face(seed=8))
        self.assertLess(result["match"], 0.5)
        self.assertIn("differently", suspects.moments[0]["text"])

    def test_finds_a_mouth_that_does_not_move(self):
        still = [face_with_mouth(4) for _ in TIMES_OF_FRAMES]
        result, suspects = self.compare(speaking_face(), still)
        self.assertEqual(kinds(suspects), ["lips"])
        self.assertIn("hardly moves in the clip", describe_lips(result))

    def test_does_not_compare_without_a_face(self):
        result, suspects = self.compare(speaking_face(), [{} for _ in TIMES_OF_FRAMES])
        self.assertEqual(result["seen_share"], {"source": 1.0, "clip": 0.0, "both": 0.0})
        self.assertIn("not compared, a mouth is seen at the same moments in 0% of the time", describe_lips(result))
        self.assertEqual(suspects.moments, [])

    def test_needs_the_mouth_in_both_at_the_same_moments(self):
        source = [people if time < 2.7 else {} for time, people in zip(TIMES_OF_FRAMES, speaking_face(), strict=True)]
        clip = [
            people if time > 1.3 else {} for time, people in zip(TIMES_OF_FRAMES, speaking_face(seed=8), strict=True)
        ]
        result, suspects = self.compare(source, clip)
        self.assertGreater(min(result["seen_share"]["source"], result["seen_share"]["clip"]), 0.6)
        self.assertLess(result["seen_share"]["both"], 0.5)
        self.assertIn("not_compared", result)
        self.assertEqual(suspects.moments, [])


class BodyTest(support.unittest.TestCase):
    def compare_hands(self, clip_joints):
        suspects = Suspects()
        with missing_values_allowed():
            return compare_hand_position(TIMES, person(), clip_joints, SECONDS, suspects), suspects

    def test_ignores_what_happens_after_the_source_ends(self):
        frame_times = np.arange(SECONDS * FRAME_RATE) / FRAME_RATE
        source, clip = make_clip(np.zeros((3 * FRAME_RATE, 4, 4))), make_clip(np.zeros((len(frame_times), 4, 4)))
        source.joints = np.repeat(person()[:1], source.count, 0)
        clip.joints = np.repeat(person()[:1], clip.count, 0)
        clip.joints[frame_times > 3, :, 0] += 200
        suspects = Suspects()
        self.assertEqual(compare_body(source, clip, suspects)["wrist_offset_start_end_px"], [[0, 0], [0, 0]])
        self.assertEqual(suspects.moments, [])

    def test_finds_hands_in_another_place(self):
        result, suspects = self.compare_hands(person(wrists_right=70))
        self.assertEqual(result["wrist_offset_px"], [70, 0])
        self.assertIn("70 px right", suspects.moments[0]["text"])

    def test_accepts_small_offsets(self):
        self.assertEqual(self.compare_hands(person(wrists_right=20))[1].moments, [])

    def test_warns_about_drift(self):
        drifting = person()
        drifting[:, WRISTS, 0] += np.linspace(-30, 30, len(TIMES))[:, None]
        result, suspects = self.compare_hands(drifting)
        self.assertTrue(result["drift"])
        self.assertEqual(suspects.moments, [])

    def test_mentions_one_hand_in_another_place(self):
        one_hand_off = person()
        one_hand_off[:, 1, 1] += 120
        suspects = self.compare_hands(one_hand_off)[1]
        self.assertEqual(kinds(suspects), ["one hand"])

    def test_skips_hidden_hands(self):
        hidden = person()
        hidden[:, WRISTS] = np.nan
        result, suspects = self.compare_hands(hidden)
        self.assertEqual(result, {"wrist_seen_share": 0.0})
        self.assertEqual(suspects.moments, [])

    def test_pairs_hands_that_were_found_in_another_order(self):
        source, clip = np.array([[100.0, 0], [300, 0]]), np.array([[310.0, 0], [105, 0]])
        closest, other = pair_wrists(source, clip)
        self.assertEqual([closest.tolist(), other.tolist()], [[5, 0], [10, 0]])

    def test_finds_a_person_of_another_size(self):
        for scale, expected in ((1.4, ["size"]), (1.05, [])):
            suspects = Suspects()
            with missing_values_allowed():
                result = compare_person_size(TIMES, person(), person(scale=scale), SECONDS, suspects)
            self.assertAlmostEqual(result["person_scale"], scale, delta=0.01)
            self.assertEqual(kinds(suspects), expected)


class PictureStabilityTest(support.unittest.TestCase):
    def test_finds_a_flash(self):
        half_size = np.full((40, 64, 36, 3), 100, np.uint8)
        half_size[20] = 110
        suspects = Suspects()
        result = find_flashes(make_clip(np.zeros((40, 8, 8)), half_size), suspects)
        self.assertEqual(kinds(suspects), ["flash"])
        self.assertAlmostEqual(suspects.moments[0]["at"], 20.5 / FRAME_RATE, delta=0.01)
        self.assertAlmostEqual(result["largest_flash_levels"], 10, delta=0.1)

    def test_measures_a_slow_change_of_brightness(self):
        half_size = np.linspace(100, 110, 40)[:, None, None, None] * np.ones((1, 64, 36, 3))
        suspects = Suspects()
        result = find_flashes(make_clip(np.zeros((40, 8, 8)), half_size.astype(np.uint8)), suspects)
        self.assertEqual(suspects.moments, [])
        for change in result["brightness_change_start_to_end_pct"]:
            self.assertGreater(change, 7)

    def test_finds_repeated_frames(self):
        pictures = moving_square()
        pictures[31:34] = pictures[30]
        suspects = Suspects()
        self.assertEqual(find_freezes(make_clip(pictures), suspects), {"repeated_frames": 3})
        self.assertEqual(kinds(suspects), ["freeze"])

    def test_finds_a_jump_unless_the_source_jumps_too(self):
        pictures = np.concatenate([moving_square(seconds=2), np.roll(moving_square(seconds=2), 25, 1)])
        clip, suspects = make_clip(pictures), Suspects()
        find_jumps(clip, None, WHOLE_PICTURE, suspects)
        self.assertEqual(kinds(suspects), ["jump"])
        with_source = Suspects()
        find_jumps(clip, make_clip(pictures), WHOLE_PICTURE, with_source)
        self.assertEqual(with_source.moments, [])

    def test_finds_something_that_shows_for_one_frame(self):
        pictures = moving_square()
        pictures[50, 250:270, 20:40] += 80
        suspects = Suspects()
        find_pops(make_clip(pictures), suspects)
        self.assertEqual(kinds(suspects)[0], "pop")
        self.assertAlmostEqual(suspects.moments[0]["at"], 50.5 / FRAME_RATE, delta=0.05)

    def test_accepts_steady_motion(self):
        clip, suspects = make_clip(moving_square()), Suspects()
        find_freezes(clip, suspects)
        find_jumps(clip, None, WHOLE_PICTURE, suspects)
        find_pops(clip, suspects)
        self.assertEqual(suspects.moments, [])


class FramingTest(support.unittest.TestCase):
    def test_finds_black_edges(self):
        half_size = np.full((20, 640, 360, 3), 120, np.uint8)
        half_size[:, :, :4] = 0
        suspects = Suspects()
        find_black_edges(make_clip(np.zeros((20, 8, 8)), half_size), suspects)
        self.assertEqual(suspects.moments[0]["text"], "black line or bar at the left")

    def test_finds_extra_hands_and_cropped_heads(self):
        hands = [{"conf": 0.9}] * 3
        people = [{"hands": hands, "faces": [{"box": [300, 0, 150, 150]}]}] * 24
        clip = make_clip(np.zeros((24, 8, 8)), np.full((24, 64, 36, 3), 120, np.uint8), people)
        suspects = Suspects()
        result = check_framing(clip, None, suspects)
        self.assertEqual(result, {"hands_max": 3, "face_seen_share": 1.0})
        self.assertEqual(set(kinds(suspects)), {"hand count", "cropped"})


class HandAreaTest(support.unittest.TestCase):
    def test_surrounds_the_wrists(self):
        clip = make_clip(np.zeros((24, 8, 8)))
        clip.joints[:, WRISTS] = [[300, 800], [420, 820]]
        self.assertEqual(find_hand_area(clip), (210, 710, 530, 930))

    def test_has_a_default_without_wrists(self):
        self.assertEqual(find_hand_area(make_clip(np.zeros((24, 8, 8)))), (0, 512, 720, 960))

    def test_reads_an_area_from_the_command(self):
        self.assertEqual(parse_hand_area("100,600,700,1000"), (100, 600, 700, 1000))


class BackgroundMatchTest(support.unittest.TestCase):
    def test_measures_scale_and_shift(self):
        blocks = np.random.default_rng(5).integers(30, 220, (64, 36, 3), dtype=np.uint8)
        approved = cv2.resize(blocks, (720, 1280), interpolation=cv2.INTER_NEAREST)
        transform = np.float32([[1.05, 0, -18 + 12], [0, 1.05, -32 - 8]])
        picture = cv2.warpAffine(approved, transform, (720, 1280), borderMode=cv2.BORDER_REPLICATE)
        everything = np.full((1280, 720), 255, np.uint8)
        scale, right, down, brightness, _ = compare_with_approved(picture, everything, approved)
        self.assertAlmostEqual(scale, 1.05, delta=0.005)
        self.assertAlmostEqual(right, 12, delta=1)
        self.assertAlmostEqual(down, -8, delta=1)
        self.assertAlmostEqual(brightness, 1, delta=0.02)

    def test_gives_up_without_features(self):
        plain = np.full((1280, 720, 3), 90, np.uint8)
        self.assertIsNone(compare_with_approved(plain, None, plain))


class ReportTest(support.unittest.TestCase):
    def test_says_how_clip_and_source_were_aligned(self):
        self.assertIn("aligned to 4.00 s (stretched 1.333 times)", describe_alignment(4, 3, True))
        self.assertIn("only in the first 3.00 s", describe_alignment(3, 4, False))
        self.assertEqual(describe_alignment(4, 3, False), "")


class SourceIntervalTest(support.StopTest):
    def choose(self, start, end, clip_duration=2):
        options = SimpleNamespace(source=support.PROJECT_FOLDER / support.small_clip(), start=start, end=end)
        return choose_source_interval(options, clip_duration)

    def test_uses_the_whole_source_when_the_lengths_agree(self):
        self.assertEqual(self.choose(None, None), (0, 2.0))

    def test_stops_when_the_range_is_wrong_or_missing(self):
        self.assert_stops("the source is only 2.0 s long", self.choose, 1, 5)
        self.assert_stops("Give the range with --from and --to", self.choose, None, None, clip_duration=6)


class CommandTest(support.unittest.TestCase):
    def test_needs_a_source_or_no_source(self):
        clip = support.demo_project() / "EP01/Phase4/raw/S01.mp4"
        result = support.run_tool("check_clip.py", clip)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("use --no-source", result.text)


@support.needs_apple_vision
class DemoClipTest(support.unittest.TestCase):
    def check(self, name, *arguments):
        episode = support.demo_project() / "EP01"
        out = support.SCRATCH / f"check_{self._testMethodName}"
        support.run_successfully(
            support.run_tool("check_clip.py", episode / f"Phase4/raw/{name}.mp4", *arguments, "--out", out)
        )
        self.assertTrue((out / "sheet.jpg").is_file() and (out / "report.md").is_file())
        return json.loads((out / "qc.json").read_text(encoding="utf-8"))

    def source(self):
        return support.demo_project() / "EP01/source/original.mov"

    def test_finds_the_three_faults(self):
        result = self.check("S02_bad", self.source(), "--from", 3.5, "--to", 8)
        found = {moment["kind"] for moment in result["suspects"]}
        self.assertLessEqual({"timing", "flash", "freeze"}, found)
        self.assertAlmostEqual(result["timing"]["median_lag_s"], 0.2, delta=0.05)

    def test_passes_a_good_clip(self):
        self.assertEqual(self.check("S01", self.source(), "--from", 0, "--to", 4.5)["suspects"], [])

    def test_works_without_source_and_with_an_approved_clip(self):
        approved = support.demo_project() / "EP01/Phase4/raw/S01.mp4"
        result = self.check("S02", "--no-source", "--match", f"{approved}@4")
        self.assertNotIn("timing", result)
        self.assertAlmostEqual(result["match"]["scale"], 1, delta=0.01)
        self.assertLess(result["match"]["brightness_ratio"], 0.98)
