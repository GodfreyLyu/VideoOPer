import json
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import support

from body_follow.body_parts import Box, parse_body_part, parse_body_parts, require_boxes_in_pictures
from body_follow.command_line import seconds_of_frames
from body_follow.contact_sheet import FILM_COLOR, SOURCE_COLOR, describe_frame, show_film, show_source, FilmView
from body_follow.finding import CLEAR, NOT_MEASURED, UNCLEAR, choose_verdict, list_findings
from body_follow.follow_json import describe_finding as finding_in_json
from body_follow.follow_measuring import (
    BodyFollow,
    PartMotion,
    combine_references,
    largest_allowed,
    measure_deviations,
    measure_pair,
    measure_body_follow,
)
from body_follow.frame_choice import MOST_FRAMES, choose_sheet_frames, choose_worst_frames
from body_follow.gap import SOURCE_BODY, Gap
from body_follow.part_tracking import LEAST_POINTS, PartTracker, find_points, follow_points, is_found
from body_follow.placed_pictures import PICTURES_AT_ONCE, PlacedPictures
from body_follow.reference_tracking import ReferenceTracker, choose_references, motion_between
from body_follow.report import describe_finding, describe_next_step, describe_verdict, report_lines
from body_follow.source_place import fill_film
from shared.ffmpeg import run_ffmpeg
from shared.picture_place import PicturePlace, parse_picture_place
from shared.video_pictures import VideoPictures

WIDTH, HEIGHT = 360, 400
FRAMES = list(range(10, 23))
REFERENCE = 16
HEAD, CHEST = Box(140, 60, 220, 140), Box(100, 220, 260, 320)
HEAD_PART, CHEST_PART = "head=140,60,220,140", "chest=100,220,260,320"
HEAD_FROM_CHEST = f"{HEAD_PART}@100,220,260,320"
LEAN = {number: (4.0 * (number - REFERENCE), 1.0 * (number - REFERENCE)) for number in FRAMES}
STILL = dict.fromkeys(FRAMES, (0.0, 0.0))


def texture(seed, width, height):
    noise = np.random.default_rng(seed).integers(0, 256, (height // 5, width // 5), np.uint8)
    return cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)


def paste_moved(picture, box, patch, shift):
    motion = np.float32([[1, 0, box.left + shift[0]], [0, 1, box.top + shift[1]]])
    size = (picture.shape[1], picture.shape[0])
    inside = cv2.warpAffine(np.ones_like(patch), motion, size) > 0
    picture[inside] = cv2.warpAffine(patch, motion, size)[inside]


def grown(box, margin=10):
    return Box(box.left - margin, box.top - margin, box.right + margin, box.bottom + margin)


def draw_body(head_shift, chest_shift):
    picture = np.full((HEIGHT, WIDTH), 90, np.uint8)
    for seed, (box, shift) in enumerate(((HEAD, head_shift), (CHEST, chest_shift))):
        outer = grown(box)
        paste_moved(picture, outer, texture(seed, outer.right - outer.left, outer.bottom - outer.top), shift)
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)


def draw_film(head_shifts, chest_shifts):
    return {number: draw_body(head_shifts[number], chest_shifts[number]) for number in FRAMES}


def turned_body():
    turned = {}
    for number, picture in draw_film(STILL, STILL).items():
        turn = cv2.getRotationMatrix2D(CHEST.center, 0.8 * (number - REFERENCE), 1)
        turned[number] = cv2.warpAffine(picture, turn, (WIDTH, HEIGHT), borderValue=(90, 90, 90))
    return turned


def with_noise(pictures, seed):
    random = np.random.default_rng(seed)
    return {
        number: np.clip(picture + random.normal(0, 8, picture.shape), 0, 255).astype(np.uint8)
        for number, picture in pictures.items()
    }


def scaled(shifts, factor):
    return {number: (x * factor, y * factor) for number, (x, y) in shifts.items()}


def enlarged(pictures, factor):
    return {number: cv2.resize(picture, None, fx=factor, fy=factor) for number, picture in pictures.items()}


def pictures_in_memory(pictures):
    return SimpleNamespace(pictures=lambda numbers: (pictures[number] for number in numbers))


def placed(pictures, place=None, film_width=None):
    height, width = pictures[REFERENCE].shape[:2]
    film_width = film_width or width
    place = place or PicturePlace(0, 0, film_width)
    return PlacedPictures(pictures_in_memory(pictures), (width, height), place, film_width)


def measure(source, film, *parts):
    return measure_body_follow(source, film, parse_body_parts(parts), FRAMES, REFERENCE)


def gap_of(distances, uncertainty=0, limit=7, part="head", against=SOURCE_BODY, numbers=None):
    deviations = np.column_stack([np.array(distances, float), np.zeros(len(distances))])
    uncertainties = np.full(len(distances), float(uncertainty))
    return Gap(part, against, list(numbers or range(len(distances))), deviations, uncertainties, limit)


def follow_of(parts, pairs=()):
    return BodyFollow(parts[0].numbers, [SimpleNamespace(gap=part) for part in parts], list(pairs))


def findings_of(*parts, pairs=()):
    return list_findings(follow_of(parts, pairs))


def ranges_of(findings):
    return [(found.kind, found.name, found.first_frame, found.last_frame) for found in findings]


def frames_over_limit(gap):
    return [gap.numbers[position] for position in np.flatnonzero(gap.is_over_limit)]


class FollowTest(support.unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = draw_film(LEAN, LEAN)

    def test_a_body_that_follows_exactly_has_no_gap(self):
        follow = measure(placed(self.body), placed(self.body), HEAD_PART, CHEST_PART)
        self.assertLess(max(gap.largest for gap in follow.gaps), 0.3)
        np.testing.assert_allclose(follow.motions[0].film_shifts[0], LEAN[FRAMES[0]], atol=0.3)

    def test_finds_a_head_that_moves_half_as_far(self):
        film = draw_film(scaled(LEAN, 0.5), LEAN)
        follow = measure(placed(self.body), placed(film), HEAD_PART, CHEST_PART)
        head, chest = follow.parts
        self.assertAlmostEqual(head.largest, np.hypot(12, 3), delta=0.4)
        self.assertEqual(frames_over_limit(head), [10, 11, 12, 13, 14, 18, 19, 20, 21, 22])
        self.assertEqual(frames_over_limit(chest), [])
        self.assertAlmostEqual(follow.pairs[0].largest, head.largest, delta=0.4)

    def test_finds_a_drift_of_a_body_that_stands_still(self):
        drift = {number: (0.0, max(0, number - REFERENCE) * 2.0) for number in FRAMES}
        still = draw_film(STILL, STILL)
        follow = measure(placed(still), placed(draw_film(STILL, drift)), HEAD_PART, CHEST_PART)
        self.assertEqual(frames_over_limit(follow.parts[0]), [])
        self.assertEqual(frames_over_limit(follow.parts[1]), [18, 19, 20, 21, 22])
        self.assertEqual(follow.parts[1].worst_frame, 22)

    def test_a_film_that_stands_still_does_not_follow_a_moving_source(self):
        follow = measure(placed(self.body), placed(draw_film(STILL, STILL)), HEAD_PART, CHEST_PART)
        found = [("clear", "head", 10, 22), ("clear", "chest", 10, 22)]
        self.assertCountEqual(ranges_of(list_findings(follow)), found)

    def test_an_error_in_the_reference_frame_does_not_spread_to_the_others(self):
        shifts = STILL | {REFERENCE: (12.0, 0.0)}
        follow = measure(placed(draw_film(STILL, STILL)), placed(draw_film(shifts, STILL)), HEAD_PART)
        self.assertEqual(ranges_of(list_findings(follow)), [(UNCLEAR, "head", REFERENCE, REFERENCE)])

    def test_a_part_that_is_wrong_in_most_frames_is_still_found(self):
        shifts = {number: (12.0 if number < 18 else 0.0, 0.0) for number in FRAMES}
        follow = measure(placed(draw_film(STILL, STILL)), placed(draw_film(shifts, STILL)), HEAD_PART)
        self.assertEqual(ranges_of(list_findings(follow)), [(CLEAR, "head", 18, 22)])

    def test_the_result_hardly_depends_on_the_reference_frame_and_the_box_in_noisy_pictures(self):
        drift = {number: (0.0, max(0, number - 14) * 2.0) for number in FRAMES}
        source, film = [with_noise(draw_film(STILL, shifts), seed) for seed, shifts in ((1, STILL), (2, drift))]
        for reference, box in ((FRAMES[0], CHEST_PART), (FRAMES[-1], "chest=115,220,275,320")):
            follow = measure_body_follow(placed(source), placed(film), parse_body_parts([box]), FRAMES, reference)
            worst = list_findings(follow)[0]
            self.assertEqual((worst.kind, worst.last_frame), (CLEAR, FRAMES[-1]))
            self.assertAlmostEqual(follow.parts[0].deviations[-1, 1], 12, delta=1)

    def test_parts_that_follow_late_together_do_not_come_apart(self):
        film = draw_film(scaled(LEAN, 0.5), scaled(LEAN, 0.5))
        follow = measure(placed(self.body), placed(film), HEAD_PART, CHEST_PART)
        self.assertTrue(all(frames_over_limit(gap) for gap in follow.parts))
        self.assertLess(follow.pairs[0].largest, 0.5)

    def test_a_lost_part_is_not_measured_and_found_again(self):
        film = dict(self.body)
        for number in (18, 19):
            film[number] = np.full_like(film[number], 90)
        head = measure(placed(self.body), placed(film), HEAD_PART).parts[0]
        self.assertEqual(head.unmeasured_frames, [18, 19])
        self.assertLess(head.largest, 0.3)

    def test_a_jump_too_large_to_follow_does_not_pass(self):
        film = draw_film(STILL | {number: (-110.0, 120.0) for number in (18, 19)}, STILL)
        follow = measure(placed(draw_film(STILL, STILL)), placed(film), HEAD_PART)
        self.assertEqual(ranges_of(list_findings(follow)), [(NOT_MEASURED, "head", 18, 19)])

    def test_a_part_without_texture_is_never_measured(self):
        smooth = {number: np.full((HEIGHT, WIDTH, 3), 90, np.uint8) for number in FRAMES}
        follow = measure(placed(self.body), placed(smooth), HEAD_PART)
        self.assertTrue(follow.parts[0].is_never_measured)
        findings = list_findings(follow)
        self.assertEqual(ranges_of(findings), [(NOT_MEASURED, "head", 10, 22)])
        lines = report_lines("a", "b", follow, findings, REFERENCE, [10], {})
        self.assertEqual(lines[0], "# Unclear: head")
        self.assertIn("| not measured |", "\n".join(lines))

    def test_a_part_that_is_never_found_does_not_disturb_the_others(self):
        film = {number: picture.copy() for number, picture in self.body.items()}
        for picture in film.values():
            picture[:180] = 90
        follow = measure(placed(self.body), placed(film), HEAD_PART, CHEST_PART)
        self.assertTrue(follow.parts[0].is_never_measured)
        self.assertLess(follow.parts[1].largest, 0.3)


class SourcePlaceTest(support.StopTest):
    def test_a_head_is_compared_with_the_chest_of_a_source_without_a_head(self):
        source = placed(
            {number: picture[200:] for number, picture in draw_film(LEAN, LEAN).items()},
            PicturePlace(0, 200, WIDTH),
            WIDTH,
        )
        for factor, lasts in ((1, False), (-1, True)):
            film = placed(draw_film(scaled(LEAN, factor), LEAN))
            head = measure(source, film, HEAD_FROM_CHEST).parts[0]
            self.assertEqual(bool(frames_over_limit(head)), lasts)

    def test_a_predicted_head_turns_with_the_chest(self):
        turned = turned_body()
        follow = measure(placed(turned), placed(turned), HEAD_FROM_CHEST, CHEST_PART)
        head_path = np.linalg.norm(follow.motions[0].film_shifts, axis=1).max()
        self.assertGreater(head_path, 13)
        self.assertLess(follow.parts[0].largest, 1)

    def test_a_source_of_double_size_is_measured_in_pixels_of_the_film(self):
        body = draw_film(LEAN, LEAN)
        source = placed(
            enlarged({number: picture[200:] for number, picture in body.items()}, 2), PicturePlace(0, 200, WIDTH), WIDTH
        )
        follow = measure(source, placed(body), CHEST_PART)
        np.testing.assert_allclose(follow.motions[0].source_shifts[0], LEAN[FRAMES[0]], atol=0.4)
        self.assertLess(follow.parts[0].largest, 0.5)

    def test_numbers_and_limits_grow_with_the_film(self):
        small = draw_film(scaled(LEAN, 0.5), LEAN), draw_film(LEAN, LEAN)
        film, source = [enlarged(pictures, 2) for pictures in small]
        follow = measure(placed(source), placed(film), "head=280,120,440,280")
        self.assertEqual(follow.parts[0].limit, 7)
        self.assertAlmostEqual(follow.parts[0].largest, 2 * np.hypot(12, 3), delta=0.8)
        parts = parse_body_parts([HEAD_FROM_CHEST, CHEST_PART])
        self.assertEqual([largest_allowed(part, 1440) for part in parts], [40, 14])

    def test_a_pair_is_as_uncertain_as_both_parts_together(self):
        first = gap_of([9, -2], uncertainty=2, limit=20)
        pair = measure_pair(first, gap_of([-3, 1], uncertainty=3, part="chest"))
        self.assertEqual((pair.name, pair.limit), ("head and chest", 20))
        self.assertEqual((pair.deviations[:, 0].tolist(), pair.uncertainty.tolist()), ([12, -3], [5, 5]))

    def test_a_cropped_source_of_another_size_at_an_offset_gives_the_motion_of_the_film(self):
        turned = turned_body()
        cropped = {number: picture[200:, 60:300] for number, picture in turned.items()}
        source = placed(enlarged(cropped, 1.5), PicturePlace(60, 200, 240), WIDTH)
        follow = measure(source, placed(turned), CHEST_PART, HEAD_FROM_CHEST)
        self.assertGreater(np.linalg.norm(follow.motions[1].source_shifts, axis=1).max(), 13)
        chest = follow.motions[0]
        np.testing.assert_allclose(chest.source[..., :2], chest.film[..., :2], atol=0.01)
        np.testing.assert_allclose(chest.source[..., 2], chest.film[..., 2], atol=2)
        self.assertLess(max(gap.largest for gap in follow.parts), 1)

    def test_reads_the_place(self):
        self.assertEqual(parse_picture_place("-20,400,720", "the source"), (-20, 400, 720))
        for text in ("0,400", "0,400,0", "0,400,-7", "a,b,c"):
            self.assert_stops("the place of the source must be", parse_picture_place, text, "the source")

    def test_a_motion_in_the_film_leads_back_to_the_measured_picture(self):
        pictures = PlacedPictures(None, (1620, 1080), PicturePlace(60, 200, 540), 1080)
        motion = cv2.getRotationMatrix2D((100, 90), 7, 1.1)
        np.testing.assert_allclose(pictures.motion_to_measure(pictures.motion_in_film(motion)), motion)

    def test_stops_when_the_shapes_do_not_match(self):
        self.assertEqual(fill_film((1080, 1920), (720, 1280)), (0, 0, 720))
        self.assert_stops("the source is 1620x1080 and the film 720x1280", fill_film, (1620, 1080), (720, 1280))


class BodyPartTest(support.StopTest):
    def test_reads_boxes(self):
        part = parse_body_part(HEAD_FROM_CHEST)
        self.assertEqual((part.name, part.film_box, part.source_box), ("head", HEAD, CHEST))
        self.assertEqual([parse_body_part(text).is_predicted for text in (HEAD_FROM_CHEST, HEAD_PART)], [True, False])

    def test_explains_a_wrong_part(self):
        for text in (
            "head",
            "head=1,2,3",
            "=1,2,3,4",
            "head=1,2,3,4@",
            "head=1,2,3,4@5,6",
            "head=a,b,c,d",
            "a|b=1,2,3,4",
        ):
            self.assert_stops("a part must look like", parse_body_part, text)
        self.assert_stops("its own name", parse_body_parts, [HEAD_PART, HEAD_PART])

    def test_stops_when_a_box_is_outside_or_has_no_size(self):
        film, source = Box(0, 0, 720, 1280), Box(0, 400, 720, 880)
        for box in ("0,500,721,600", "0,500,10,1281", "10,500,10,600", "20,600,30,500"):
            parts = [parse_body_part(f"head={box}")]
            self.assert_stops("the box of head is not within the film", require_boxes_in_pictures, parts, film, source)
        for text in (HEAD_PART, "head=0,500,10,600@0,300,10,500"):
            message = "the source does not show the box of head. In the film it covers x 0 to 720 and y 400 to 880"
            self.assert_stops(message, require_boxes_in_pictures, [parse_body_part(text)], film, source)


class PictureOrderTest(support.unittest.TestCase):
    def test_reads_backwards_in_portions(self):
        asked = []

        def pictures(numbers):
            asked.append(len(numbers))
            return (np.full((4, 4, 3), number, np.uint8) for number in numbers)

        numbers = list(range(PICTURES_AT_ONCE + 5))
        reader = PlacedPictures(SimpleNamespace(pictures=pictures), (4, 4), PicturePlace(0, 0, 4), 4)
        self.assertEqual([picture[0, 0] for picture in reader.backwards(numbers)], numbers[::-1])
        self.assertEqual(asked, [PICTURES_AT_ONCE, 5])

    def test_trusts_only_points_that_lead_back_to_their_start(self):
        start, moved = [draw_body((shift, 0), (0, 0))[..., 0] for shift in (0, 8)]
        points = find_points(start, HEAD)
        covered = moved.copy()
        covered[60:100] = texture(9, WIDTH, 40)
        _, steady = follow_points(start, covered, points, points)
        upper = points[:, 1] < 90
        self.assertLess(steady[upper].mean(), 0.6)
        self.assertGreater(steady[points[:, 1] > 125].mean(), 0.9)

    def test_follows_through_the_last_good_picture(self):
        start, between = [draw_body((shift, 0), (0, 0))[..., 0] for shift in (0, 8)]
        tracker = PartTracker(start, HEAD)
        self.assertGreater(len(tracker.points), LEAST_POINTS)
        self.assertTrue(is_found(tracker.follow(between)))
        tracker.reference = np.zeros_like(start)
        motion = tracker.follow(draw_body((14, 0), (0, 0))[..., 0])
        np.testing.assert_allclose(motion @ [180, 100, 1], [194, 100], atol=0.3)


class ContactSheetTest(support.unittest.TestCase):
    def setUp(self):
        part = parse_body_part(HEAD_FROM_CHEST)
        source, film = [np.array([np.eye(2, 3)] * 3) for _ in range(2)]
        source[0, 0, 2] = 40
        gap = gap_of([-40, 0, 0])
        self.motion = PartMotion(part, source, film, gap)
        self.area = Box(0, 0, WIDTH, HEIGHT)
        self.picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

    def draw(self, show):
        return np.array(show(FilmView(self.area), self.picture, self.area, [self.motion], 0))

    def assert_box(self, view, box, color):
        height = round(box.center[1])
        for edge in (box.left, box.right):
            near = view[height, edge - 2 : edge + 3].tolist()
            self.assertIn(list(color), near)

    def test_shows_the_box_in_the_film_and_where_the_source_carries_it(self):
        view = self.draw(show_film)
        self.assert_box(view, HEAD, FILM_COLOR)
        self.assert_box(view, HEAD._replace(left=HEAD.left + 40, right=HEAD.right + 40), SOURCE_COLOR)

    def test_shows_the_moved_box_in_the_source(self):
        view = self.draw(show_source)
        self.assert_box(view, CHEST._replace(left=CHEST.left + 40, right=CHEST.right + 40), SOURCE_COLOR)


class ReferenceTest(support.unittest.TestCase):
    def test_spreads_the_references_over_the_frames_in_which_the_part_was_found(self):
        motions = np.zeros((100, 2, 3))
        self.assertEqual(choose_references(motions, motions).tolist(), [10, 30, 50, 70, 90])
        motions[:50] = np.nan
        self.assertEqual(choose_references(np.zeros_like(motions), motions).tolist(), [55, 65, 75, 85, 95])
        self.assertEqual(choose_references(motions[:50], motions[:50]).tolist(), [])

    def test_the_motion_between_two_frames_leads_from_one_to_the_other(self):
        turn = cv2.getRotationMatrix2D((180, 200), 10, 1)
        later = cv2.getRotationMatrix2D((100, 90), -5, 1)
        between = motion_between(turn, later)
        point = np.array([150, 250, 1])
        np.testing.assert_allclose(between @ [*(turn @ point), 1], later @ point)

    def test_looks_for_points_where_the_part_is_in_the_reference_frame(self):
        moved = np.array([[[1, 0, 30], [0, 1, 0]]] * 2, float)
        pictures = placed({REFERENCE: draw_body((30, 0), (0, 0))})
        tracker = ReferenceTracker(pictures, HEAD, moved, 0, next(pictures.forwards([REFERENCE])))
        points = tracker.tracker.points * pictures.pixel_size
        self.assertGreater(points[:, 0].min(), HEAD.left + 28)
        self.assertGreater(points[:, 0].max(), HEAD.right + 20)

    def test_measures_at_the_middle_of_the_part_in_the_reference_frame(self):
        part = parse_body_part(CHEST_PART)
        film = np.array([np.eye(2, 3)] * 3) + [[0, 0, 100], [0, 0, 0]]
        turns = [cv2.getRotationMatrix2D((280, 270), angle, 1) for angle in (0, 0, 20)]
        deviations, _ = measure_deviations(part, 7, film, [0], [np.array([np.eye(2, 3)] * 3)], [np.array(turns)])
        np.testing.assert_allclose(deviations, 0, atol=1e-6)

    def test_a_box_that_reaches_over_the_edge_still_gives_points(self):
        self.assertGreater(len(find_points(draw_body((-150, 0), (0, 0))[..., 0], Box(-10, 60, 70, 140))), LEAST_POINTS)

    def test_one_reference_that_fails_makes_the_measurement_uncertain_but_moves_nothing(self):
        deviations = np.zeros((5, 3, 2))
        deviations[4, 1] = (30, 40)
        middle, uncertainty = combine_references(deviations, 60)
        self.assertEqual((middle.tolist(), uncertainty.tolist()), ([[0, 0]] * 3, [0, 50, 0]))

    def test_a_frame_that_most_references_lose_is_not_measured(self):
        deviations = np.zeros((5, 2, 2))
        deviations[:2, 0], deviations[:3, 1] = np.nan, np.nan
        middle, uncertainty = combine_references(deviations, 7)
        self.assertEqual(np.isfinite(middle[:, 0]).tolist(), [True, False])
        self.assertEqual(np.isfinite(uncertainty).tolist(), [True, False])

    def test_an_uncertainty_above_the_limit_is_a_measurement_only_when_the_part_is_clearly_over_it(self):
        deviations = np.zeros((5, 4, 2))
        deviations[:, :, 0] = (5, 5, 10, 30)
        deviations[4, :, 1] = (6, 40, 8, 8)
        middle, uncertainty = combine_references(deviations, 7)
        self.assertEqual(np.isfinite(middle[:, 0]).tolist(), [True, False, False, True])
        self.assertEqual(np.isfinite(uncertainty).tolist(), [True, False, False, True])


class FindingTest(support.unittest.TestCase):
    def test_five_frames_over_the_limit_are_a_clear_mismatch(self):
        for frames, kind in ((4, UNCLEAR), (5, CLEAR)):
            self.assertEqual(ranges_of(findings_of(gap_of([9] * frames + [0] * 50))), [(kind, "head", 0, frames - 1)])

    def test_an_uncertain_measurement_is_no_clear_mismatch(self):
        for uncertainty, kind in ((1.9, CLEAR), (2.1, UNCLEAR)):
            self.assertEqual([found.kind for found in findings_of(gap_of([9] * 50, uncertainty))], [kind])

    def test_nearby_ranges_are_one_finding(self):
        for between, ranges in ((15, [(0, 20)]), (16, [(0, 2), (19, 21)])):
            findings = findings_of(gap_of([9] * 3 + [0] * between + [9] * 3))
            self.assertEqual([(found.first_frame, found.last_frame) for found in findings], ranges)
        self.assertEqual(findings_of(gap_of([9, 9, 0] * 10))[0].frames_over_limit, 20)

    def test_unmeasured_frames_do_not_split_a_finding(self):
        found = ranges_of(findings_of(gap_of([9] * 3 + [np.nan] * 30 + [9] * 3)))
        self.assertEqual(found, [(CLEAR, "head", 0, 35), (NOT_MEASURED, "head", 3, 32)])

    def test_names_real_frames_when_the_numbers_go_in_steps(self):
        found = findings_of(gap_of([0, 9, 9, 9, 12, 9, 0], numbers=range(0, 14, 2)))[0]
        self.assertEqual((found.first_frame, found.last_frame, found.worst_frame), (2, 10, 8))

    def test_the_worst_comes_first(self):
        unclear, clear = gap_of([30] + [0] * 49, part="head"), gap_of([8] * 50, part="chest")
        worse, lost = gap_of([0] * 40 + [9] * 10, part="arm"), gap_of([np.nan] * 50, part="collar")
        found = findings_of(unclear, clear, worse, lost, pairs=[gap_of([0] * 50)] * 6)
        self.assertEqual([each.part for each in found], ["arm", "chest", "head", "collar"])

    def test_two_parts_come_apart_only_where_neither_has_the_fault_itself(self):
        good, pair = gap_of([6] * 50), gap_of([9] * 50, part="head", against="chest")
        for chest, ranges in (
            ([-3] * 50, [(CLEAR, "head and chest", 0, 49)]),
            ([9] * 50, [(CLEAR, "chest", 0, 49)]),
            ([0] * 30 + [8] * 20, [(CLEAR, "head and chest", 0, 29), (CLEAR, "chest", 30, 49)]),
            ([0] * 46 + [8] * 4, [(CLEAR, "head and chest", 0, 45), (UNCLEAR, "chest", 46, 49)]),
            ([-3] * 20 + [8] * 5 + [-3] * 25, [(CLEAR, "head and chest", 0, 49), (CLEAR, "chest", 20, 24)]),
        ):
            self.assertEqual(ranges_of(findings_of(good, gap_of(chest, part="chest"), pairs=[pair])), ranges)
            self.assertEqual(ranges_of(findings_of(gap_of(chest), good, pairs=[pair]))[0][0], ranges[0][0])

    def test_a_pair_names_its_worst_frame_outside_the_fault_of_a_part(self):
        pair = gap_of([9] * 20 + [40] * 5 + [9] * 2, against="chest")
        chest = gap_of([0] * 20 + [30] * 5 + [0] * 2, part="chest")
        found = findings_of(gap_of([0] * 27), chest, pairs=[pair])[1]
        self.assertEqual((found.name, found.worst_frame, found.frames_over_limit), ("head and chest", 0, 22))

    def test_a_pair_is_clear_only_by_frames_without_the_fault_of_a_part(self):
        pair, chest = gap_of([9] * 14, against="chest"), gap_of([0] * 2 + [8] * 10 + [0] * 2, part="chest")
        found = findings_of(gap_of([0] * 14), chest, pairs=[pair])
        self.assertEqual(ranges_of(found), [(CLEAR, "chest", 2, 11), (UNCLEAR, "head and chest", 0, 13)])

    def test_a_single_frame_that_was_not_measured_does_not_pass(self):
        self.assertEqual(ranges_of(findings_of(gap_of([1] * 999 + [np.nan]))), [(NOT_MEASURED, "head", 999, 999)])
        found = findings_of(gap_of([1] * 9), gap_of([1] * 8 + [np.nan], part="chest"), pairs=[gap_of([0] * 9)])
        self.assertEqual(ranges_of(found), [(NOT_MEASURED, "chest", 8, 8)])

    def test_parts_lost_together_are_one_finding(self):
        lost = [1] * 20 + [np.nan] * 20
        pair = gap_of(lost, against="chest")
        found = findings_of(gap_of(lost), gap_of(lost, part="chest"), pairs=[pair])
        self.assertEqual(ranges_of(found), [(NOT_MEASURED, "head, chest", 20, 39)])


class VerdictTest(support.unittest.TestCase):
    def describe(self, *parts):
        findings = findings_of(*parts)
        return choose_verdict(findings), describe_verdict(findings)

    def test_the_verdict_names_the_parts(self):
        uncertain = gap_of([9] * 20, 5)
        self.assertEqual(self.describe(gap_of([9] * 20)), ("clear mismatch", "Clear mismatch: head"))
        self.assertEqual(self.describe(uncertain), ("unclear", "Unclear: head"))
        self.assertEqual(self.describe(gap_of([1] * 20)), ("passes", "Passes: every part follows the source body"))

    def test_a_clear_mismatch_outweighs_an_unclear_one(self):
        parts = gap_of([9] * 20, 5), gap_of([9] * 20, part="chest")
        findings = list_findings(follow_of(parts, [gap_of([0] * 20)]))
        self.assertEqual(describe_verdict(findings), "Clear mismatch: chest")

    def test_warns_that_the_named_frames_may_be_the_good_ones(self):
        for uncertainty, last_words in ((0, "say why it may stay."), (5, "whether they pass.")):
            follow = follow_of([gap_of([1] * 20 + [0] + [9] * 10, uncertainty)])
            step = describe_next_step(follow, list_findings(follow))
            self.assertIn("First compare frame 20, the usual one, with the source on the sheet.", step)
            self.assertIn("the frames below may be the good ones, so check the whole film and not an excerpt.", step)
            self.assertTrue(step.endswith(last_words))

    def test_names_no_usual_frame_when_nothing_is_over_the_limit(self):
        for distances in ([1] * 20, [np.nan] * 20):
            follow = follow_of([gap_of(distances)])
            self.assertNotIn("the usual one", describe_next_step(follow, list_findings(follow)))

    def test_says_where_the_part_lies(self):
        for right, down, text in (
            (30, 0.2, "30 px right from"),
            (-30, -12, "30 px left and 12 px up from"),
            (0, 20, "20 px down from"),
        ):
            deviations = np.array([(right, down)] * 6, float)
            gap = Gap("chest", SOURCE_BODY, list(range(6)), deviations, np.full(6, 1.5), 7)
            found = findings_of(gap)[0]
            line = describe_finding(found, {})
            self.assertIn("**Clear: chest, frames 0–5.** In frame 0 the chest is " + text, line)
            self.assertIn("from its usual place against the source body: ", line)
            self.assertIn("give or take 1.5, limit 7. Over the limit in 6 frames.", line)
            self.assertEqual((found.right, found.down), (right, down))

    def test_says_against_what_a_part_lies_and_when(self):
        pair = gap_of([9] * 6, part="head", against="chest")
        found = findings_of(gap_of([5] * 6), gap_of([4] * 6, part="chest"), pairs=[pair])[0]
        seconds = {number: number / 25 for number in range(6)}
        line = describe_finding(found, seconds)
        self.assertIn("Clear: head and chest, frames 0–5, 0.0 to 0.2 s of the film.", line)
        self.assertIn("the head is 9 px right from its usual place against the chest: ", line)
        self.assertEqual(finding_in_json(found, seconds)["last_second"], 0.2)
        self.assertIsNone(finding_in_json(found, {})["last_second"])

    def test_the_sheet_shows_the_worst_frames_apart_from_each_other(self):
        distances = [0.0] * 64
        distances[30], distances[31], distances[50] = 9, 8, 7
        frames = choose_worst_frames(follow_of([gap_of(distances)]), [])
        self.assertEqual(len(frames), MOST_FRAMES)
        self.assertLessEqual({30, 50}, set(frames))
        self.assertNotIn(31, frames)

    def test_the_sheet_shows_a_stretch_that_was_not_measured(self):
        gap = gap_of([9.0] * 20 + [np.nan] * 5 + [0.0] * 39)
        self.assertIn(22, choose_worst_frames(follow_of([gap]), findings_of(gap)))

    def test_the_sheet_shows_every_finding_before_more_frames_of_the_worst(self):
        worst, other = gap_of([30.0] * 50 + [0.0] * 50), gap_of([0.0] * 95 + [8.0] * 5, part="chest")
        follow = follow_of([worst, other], [gap_of([0.0] * 100)])
        self.assertIn(95, choose_worst_frames(follow, list_findings(follow)))

    def test_the_sheet_shows_a_usual_frame_beside_the_worst(self):
        distances = [30.0] * 60 + [np.nan, 0.5, 1.0, 1.0]
        self.assertIn(61, choose_sheet_frames(follow_of([gap_of(distances)]), []))

    def test_the_caption_names_parts_that_were_not_measured(self):
        follow = follow_of([gap_of([9, 9, 9]), gap_of([1, np.nan, 1], part="chest")])
        self.assertEqual(describe_frame(follow, 1)[0], "head: 9.0 px, not measured: chest")


class CommandTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        self.source = self.write_pictures("source/frames", draw_film(LEAN, LEAN))
        self.film = self.write_pictures("film/frames", draw_film(scaled(LEAN, 0.5), LEAN))

    def write_pictures(self, name, pictures):
        folder = self.folder / name
        folder.mkdir(parents=True)
        for number, picture in pictures.items():
            cv2.imwrite(str(folder / f"s{number}.png"), picture)
        return folder

    def check(self, *arguments, film=None):
        return support.run_tool("check_body_follow.py", self.source, film or self.film, *arguments)

    def test_writes_report_numbers_and_sheet_without_overwriting(self):
        for name in ("FOLLOW_frames", "FOLLOW_frames_02"):
            finished = self.check("--part", HEAD_PART, "--part", CHEST_PART)
            self.assertEqual(finished.exit_code, 1)
            text = finished.text
            self.assertIn("Stopped: the film has a clear mismatch: head in frames 10–22", text)
            self.assertIn("The boxes fit in frame 16", text)
            folder = self.folder / "review" / name
            report = (folder / "report.md").read_text(encoding="utf-8")
            self.assertIn(report, text)
            self.assertEqual(report.splitlines()[0], "# Clear mismatch: head")
        result = json.loads((folder / "follow.json").read_text(encoding="utf-8"))
        self.assertEqual(result["verdict"], "clear mismatch")
        head = result["findings"][0]
        self.assertEqual((head["part"], head["first_frame"], head["last_frame"]), ("head", 10, 22))
        self.assertEqual(len(result["findings"]), 1)
        self.assertEqual(result["frames"], FRAMES)
        self.assertEqual([len(part["distance"]) for part in result["parts"]], [len(FRAMES)] * 2)
        self.assertEqual(result["pairs"][0]["name"], "head and chest")
        with Image.open(folder / "sheet.jpg") as sheet:
            self.assertGreater(sheet.width, sheet.height)

    def test_an_unclear_film_is_no_failure(self):
        shifts = LEAN | {number: (LEAN[number][0] + 8, LEAN[number][1]) for number in (18, 19)}
        film = self.write_pictures("unclear/frames", draw_film(shifts, LEAN))
        text = support.run_successfully(self.check("--part", HEAD_PART, film=film))
        self.assertIn("# Unclear: head\n\nNext: First compare frame ", text)
        self.assertIn("**Unclear: head, frames 18–19.**", text)

    def test_numbers_the_frames_of_a_video(self):
        """Lets FFmpeg encode the numbered pictures as a video."""
        video = self.folder / "film.mp4"
        pictures = ("-framerate", 30, "-start_number", FRAMES[0], "-i", self.film / "s%d.png")
        run_ffmpeg(*pictures, "-pix_fmt", "yuv420p", "-crf", "12", video)
        seconds = seconds_of_frames(VideoPictures(video, 10), [12, 16])
        self.assertEqual(seconds, {12: 0.067, 16: 0.2})
        out = self.folder / "out"
        options = ("--part", CHEST_PART, "--film-first-frame", 10, "--frames", "12-20", "--reference", 15, "--out", out)
        text = support.run_successfully(self.check(*options, film=video))
        self.assertIn("# Passes: every part follows the source body\n", text)
        self.assertIn("The boxes fit in frame 15", text)
        self.assertTrue((out / "sheet.jpg").is_file())

    def test_explains_wrong_input(self):
        cases = (
            (("--part", "head=0,0,999,9"), "the box of head is not within the film, 360x400"),
            (("--part", HEAD_PART, "--reference", 99), "the reference frame 99 is not one of the checked frames 10-22"),
            (("--part", HEAD_PART, "--source-at", "0,200,180"), "the source does not show the box of head"),
            (("--part", HEAD_PART, "--frames", "10-11"), "at least 5 frames are needed"),
            ((), "--part"),
        )
        for arguments, message in cases:
            result = self.check(*arguments)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(message, result.text)
