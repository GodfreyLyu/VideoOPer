import json
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import support

from body_follow.body_parts import Box, parse_body_part, parse_body_parts, require_boxes_in_pictures
from body_follow.contact_sheet import FILM_COLOR, SOURCE_COLOR, describe_frame, show_film, show_source, FilmView
from body_follow.follow_measuring import BodyFollow, PartMotion, largest_allowed, measure_body_follow
from body_follow.frame_choice import MOST_FRAMES, choose_sheet_frames, choose_worst_frames
from body_follow.gap import Gap
from body_follow.part_tracking import LEAST_POINTS, PartTracker, find_points, follow_points, is_found
from body_follow.placed_pictures import PICTURES_AT_ONCE, PlacedPictures
from body_follow.report import headline, report_lines
from body_follow.source_place import SourcePlace, fill_film, parse_source_place
from shared.ffmpeg import run_ffmpeg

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


def scaled(shifts, factor):
    return {number: (x * factor, y * factor) for number, (x, y) in shifts.items()}


def enlarged(pictures, factor):
    return {number: cv2.resize(picture, None, fx=factor, fy=factor) for number, picture in pictures.items()}


def pictures_in_memory(pictures):
    return SimpleNamespace(pictures=lambda numbers: (pictures[number] for number in numbers))


def placed(pictures, place=None, film_width=None):
    height, width = pictures[REFERENCE].shape[:2]
    film_width = film_width or width
    place = place or SourcePlace(0, 0, film_width)
    return PlacedPictures(pictures_in_memory(pictures), (width, height), place, film_width)


def measure(source, film, *parts):
    return measure_body_follow(source, film, parse_body_parts(parts), FRAMES, REFERENCE)


def gap_of(distances, limit=7, name="head", numbers=None):
    return Gap(name, list(numbers or range(len(distances))), np.array(distances, float), limit)


def follow_of(parts, pairs=()):
    return BodyFollow(parts[0].numbers, [], parts, list(pairs))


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
        self.assertEqual(head.frames_over_limit, [10, 11, 12, 13, 14, 18, 19, 20, 21, 22])
        self.assertEqual(chest.frames_over_limit, [])
        self.assertAlmostEqual(follow.pairs[0].largest, head.largest, delta=0.4)

    def test_finds_a_drift_of_a_body_that_stands_still(self):
        drift = {number: (0.0, max(0, number - REFERENCE) * 2.0) for number in FRAMES}
        still = draw_film(STILL, STILL)
        follow = measure(placed(still), placed(draw_film(STILL, drift)), HEAD_PART, CHEST_PART)
        self.assertEqual(follow.parts[0].frames_over_limit, [])
        self.assertEqual(follow.parts[1].frames_over_limit, [18, 19, 20, 21, 22])
        self.assertEqual(follow.parts[1].worst_frame, 22)

    def test_a_film_that_stands_still_does_not_follow_a_moving_source(self):
        follow = measure(placed(self.body), placed(draw_film(STILL, STILL)), HEAD_PART, CHEST_PART)
        self.assertTrue(all(gap.is_lasting for gap in follow.parts))
        self.assertFalse(follow.pairs[0].is_lasting)

    def test_an_error_in_the_reference_frame_does_not_spread_to_the_others(self):
        shifts = STILL | {REFERENCE: (12.0, 0.0)}
        head = measure(placed(draw_film(STILL, STILL)), placed(draw_film(shifts, STILL)), HEAD_PART).parts[0]
        self.assertEqual((head.frames_over_limit, head.is_lasting), ([REFERENCE], False))

    def test_a_part_that_is_wrong_in_most_frames_is_still_found(self):
        shifts = {number: (12.0 if number < 19 else 0.0, 0.0) for number in FRAMES}
        head = measure(placed(draw_film(STILL, STILL)), placed(draw_film(shifts, STILL)), HEAD_PART).parts[0]
        self.assertEqual((head.frames_over_limit, head.is_lasting), ([19, 20, 21, 22], True))

    def test_parts_that_follow_late_together_do_not_come_apart(self):
        film = draw_film(scaled(LEAN, 0.5), scaled(LEAN, 0.5))
        follow = measure(placed(self.body), placed(film), HEAD_PART, CHEST_PART)
        self.assertTrue(all(gap.frames_over_limit for gap in follow.parts))
        self.assertLess(follow.pairs[0].largest, 0.5)

    def test_a_lost_part_is_not_measured_and_found_again(self):
        film = dict(self.body)
        for number in (18, 19):
            film[number] = np.full_like(film[number], 90)
        head = measure(placed(self.body), placed(film), HEAD_PART).parts[0]
        self.assertEqual(head.unmeasured_frames, [18, 19])
        self.assertLess(head.largest, 0.3)
        self.assertFalse(head.is_hardly_measured)

    def test_a_part_without_texture_is_never_measured(self):
        smooth = {number: np.full((HEIGHT, WIDTH, 3), 90, np.uint8) for number in FRAMES}
        follow = measure(placed(self.body), placed(smooth), HEAD_PART)
        self.assertTrue(follow.parts[0].is_never_measured)
        self.assertIn("Hardly measured, so nothing is proven: head", headline(follow)[0])
        self.assertIn("| not measured |", "\n".join(report_lines("a", "b", follow, REFERENCE, [10])))


class SourcePlaceTest(support.StopTest):
    def test_a_head_is_compared_with_the_chest_of_a_source_without_a_head(self):
        source = placed(
            {number: picture[200:] for number, picture in draw_film(LEAN, LEAN).items()},
            SourcePlace(0, 200, WIDTH),
            WIDTH,
        )
        for factor, lasts in ((1, False), (-1, True)):
            film = placed(draw_film(scaled(LEAN, factor), LEAN))
            head = measure(source, film, HEAD_FROM_CHEST).parts[0]
            self.assertEqual(bool(head.frames_over_limit), lasts)

    def test_a_predicted_head_turns_with_the_chest(self):
        turned = turned_body()
        follow = measure(placed(turned), placed(turned), HEAD_FROM_CHEST, CHEST_PART)
        head_path = np.linalg.norm(follow.motions[0].film_shifts, axis=1).max()
        self.assertGreater(head_path, 13)
        self.assertLess(follow.parts[0].largest, 1)

    def test_a_source_of_double_size_is_measured_in_pixels_of_the_film(self):
        body = draw_film(LEAN, LEAN)
        source = placed(
            enlarged({number: picture[200:] for number, picture in body.items()}, 2), SourcePlace(0, 200, WIDTH), WIDTH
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
        limits = [largest_allowed(chosen, 1440) for chosen in (parts[1:], parts[:1], parts)]
        self.assertEqual(limits, [14, 40, 40])

    def test_a_cropped_source_of_another_size_at_an_offset_gives_the_motion_of_the_film(self):
        turned = turned_body()
        cropped = {number: picture[200:, 60:300] for number, picture in turned.items()}
        source = placed(enlarged(cropped, 1.5), SourcePlace(60, 200, 240), WIDTH)
        follow = measure(source, placed(turned), CHEST_PART, HEAD_FROM_CHEST)
        self.assertGreater(np.linalg.norm(follow.motions[1].source_shifts, axis=1).max(), 13)
        chest = follow.motions[0]
        np.testing.assert_allclose(chest.source[..., :2], chest.film[..., :2], atol=0.01)
        np.testing.assert_allclose(chest.source[..., 2], chest.film[..., 2], atol=2)
        self.assertLess(max(gap.largest for gap in follow.parts), 1)

    def test_reads_the_place(self):
        self.assertEqual(parse_source_place("-20,400,720"), (-20, 400, 720))
        for text in ("0,400", "0,400,0", "0,400,-7", "a,b,c"):
            self.assert_stops("the place of the source must be", parse_source_place, text)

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
        reader = PlacedPictures(SimpleNamespace(pictures=pictures), (4, 4), SourcePlace(0, 0, 4), 4)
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
        self.motion = PartMotion(part, source, film)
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


class VerdictTest(support.unittest.TestCase):
    def assert_does_not_follow(self, *gaps):
        self.assertIn("Does not follow the body: head. Look", headline(follow_of(list(gaps)))[0])

    def test_a_few_frames_over_the_limit_are_no_lasting_gap(self):
        gap = gap_of([9, 9, 0, 9] + [0] * 196)
        self.assertEqual((gap.frames_over_limit, gap.is_lasting), ([0, 1, 3], False))

    def test_many_stray_frames_are_a_lasting_gap(self):
        for strays, is_lasting in ((6, False), (7, True)):
            self.assertEqual(gap_of([9, 0] * strays + [0] * (200 - 2 * strays)).is_lasting, is_lasting)

    def test_three_frames_in_a_row_are_a_lasting_gap(self):
        self.assert_does_not_follow(gap_of([9, 9, 9] + [0] * 197))

    def test_frame_numbers_in_steps_hide_no_gap(self):
        self.assert_does_not_follow(gap_of([9, 9, 9] + [0] * 197, numbers=range(0, 400, 2)))

    def test_an_unmeasured_frame_does_not_end_a_gap(self):
        self.assert_does_not_follow(gap_of([9, 9, np.nan, 9] + [0] * 196))

    def test_a_gap_that_keeps_coming_back_is_lasting(self):
        self.assert_does_not_follow(gap_of([25, 25, 0] * 10))

    def test_names_what_does_not_follow_and_what_comes_apart(self):
        bad, good = gap_of([9, 9, 9]), gap_of([1, 1, 1], name="chest")
        lines = headline(follow_of([bad, good], [gap_of([9, 9, 9], name="head and chest")]))
        self.assertIn("Does not follow the body: head. Look", lines[0])
        self.assertIn("Comes apart: head and chest. Look", lines[1])

    def test_frames_over_the_limit_are_not_called_good(self):
        lines = headline(follow_of([gap_of([1, 9, 9] + [1] * 197)]))
        self.assertEqual(lines, ["**No lasting gap, but over the limit in 2 of 200 frames: 1–2. Look there.**"])

    def test_a_good_result_has_no_frame_over_the_limit(self):
        self.assertEqual(headline(follow_of([gap_of([1] * 4)])), ["**Every part follows the body in all 4 frames.**"])

    def test_a_part_measured_in_half_of_the_frames_counts(self):
        for lost, is_named in ((5, False), (6, True)):
            lines = headline(follow_of([gap_of([1] * (10 - lost) + [np.nan] * lost)]))
            self.assertEqual("Hardly measured" in lines[0], is_named)

    def test_unmeasured_frames_are_never_called_good(self):
        lines = headline(follow_of([gap_of([1, np.nan, 1, 1])]))
        self.assertEqual(
            lines, ["**Every part follows the body where it was measured.**", "Not every part was measured in 1."]
        )
        lines = headline(follow_of([gap_of([1, np.nan, np.nan, np.nan])]))
        self.assertIn("Hardly measured, so nothing is proven: head", lines[0])

    def test_the_sheet_shows_the_worst_frames_apart_from_each_other(self):
        distances = [0.0] * 64
        distances[30], distances[31], distances[50] = 9, 8, 7
        frames = choose_worst_frames(follow_of([gap_of(distances)]))
        self.assertEqual(len(frames), MOST_FRAMES)
        self.assertLessEqual({30, 50}, set(frames))
        self.assertNotIn(31, frames)

    def test_the_sheet_shows_a_stretch_that_was_not_measured(self):
        distances = [9.0] * 20 + [np.nan] * 5 + [0.0] * 39
        self.assertIn(22, choose_worst_frames(follow_of([gap_of(distances)])))

    def test_the_sheet_shows_a_usual_frame_beside_the_worst(self):
        distances = [30.0] * 60 + [np.nan, 0.5, 1.0, 1.0]
        self.assertIn(61, choose_sheet_frames(follow_of([gap_of(distances)])))

    def test_the_caption_names_parts_that_were_not_measured(self):
        follow = follow_of([gap_of([9, 9, 9]), gap_of([1, np.nan, 1], name="chest")])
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
            text = support.run_successfully(self.check("--part", HEAD_PART, "--part", CHEST_PART))
            self.assertIn("Does not follow the body: head.", text)
            self.assertIn("The boxes fit in frame 16", text)
            folder = self.folder / "review" / name
            self.assertIn((folder / "report.md").read_text(encoding="utf-8"), text)
        result = json.loads((folder / "follow.json").read_text(encoding="utf-8"))
        self.assertEqual(result["frames"], FRAMES)
        self.assertEqual([len(part["distance"]) for part in result["parts"]], [len(FRAMES)] * 2)
        self.assertEqual(result["pairs"][0]["name"], "head and chest")
        with Image.open(folder / "sheet.jpg") as sheet:
            self.assertGreater(sheet.width, sheet.height)

    def test_numbers_the_frames_of_a_video(self):
        """Lets FFmpeg encode the numbered pictures as a video."""
        video = self.folder / "film.mp4"
        pictures = ("-framerate", 30, "-start_number", FRAMES[0], "-i", self.film / "s%d.png")
        run_ffmpeg(*pictures, "-pix_fmt", "yuv420p", "-crf", "12", video)
        out = self.folder / "out"
        options = ("--part", CHEST_PART, "--film-first-frame", 10, "--frames", "12-20", "--reference", 15, "--out", out)
        text = support.run_successfully(self.check(*options, film=video))
        self.assertIn("Every part follows the body in all 9 frames", text)
        self.assertIn("The boxes fit in frame 15", text)
        self.assertTrue((out / "sheet.jpg").is_file())

    def test_explains_wrong_input(self):
        cases = (
            (("--part", "head=0,0,999,9"), "the box of head is not within the film, 360x400"),
            (("--part", HEAD_PART, "--reference", 99), "the reference frame 99 is not one of the checked frames 10-22"),
            (("--part", HEAD_PART, "--source-at", "0,200,180"), "the source does not show the box of head"),
            (("--part", HEAD_PART, "--frames", "10-11"), "at least 3 frames are needed"),
            ((), "--part"),
        )
        for arguments, message in cases:
            result = self.check(*arguments)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(message, result.text)
