import json

import cv2
import numpy as np
from PIL import Image

import support

from outline_check.contact_sheet import MARK_COLOR, TILE, choose_moments, pictures_to_show
from outline_check.film import Film, change_in_place, confirm_with_film
from outline_check.flashes import check_outline
from outline_check.mask_folder import MaskFolder
from outline_check.mask_reading import read_mask
from outline_check.odd_places import OddPlace
from outline_check.report import ROWS, report_lines
from shared.numbered_pictures import PictureFolder

WIDTH, HEIGHT = 360, 640
NOTCH = ((120, 400), 10)
PATCH = ((60, 200), 10)
HOLE = ((180, 400), 10)
FRAMES = range(20, 30)
EMPTY_MASK = np.zeros((HEIGHT, WIDTH), np.uint8)
FULL_MASK = np.full((HEIGHT, WIDTH), 255, np.uint8)


def person(shift=0, scale=1):
    mask = np.zeros((round(HEIGHT * scale), round(WIDTH * scale)), np.uint8)
    head, body = ((180 + shift, 220), (50, 60)), ((120 + shift, 300), (240 + shift, 560))
    cv2.ellipse(mask, *[tuple(round(value * scale) for value in pair) for pair in head], 0, 0, 360, 255, -1)
    cv2.rectangle(mask, *[tuple(round(value * scale) for value in corner) for corner in body], 255, -1)
    return mask


def with_circle(mask, circle, color, scale=1):
    (column, row), radius = circle
    center = round(column * scale), round(row * scale)
    return cv2.circle(mask.copy(), center, round(radius * scale), color, -1)


def with_finger(mask, left, scale=1):
    mask = mask.copy()
    mask[180 * scale : 220 * scale, left * scale : (left + 15) * scale] = 255
    return mask


def soften(mask):
    return cv2.GaussianBlur(mask, (0, 0), 2)


def write_pictures(folder, pictures):
    folder.mkdir(parents=True)
    for number, picture in pictures.items():
        cv2.imwrite(str(folder / f"{number:04d}.png"), picture)
    return folder


class OutlineTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.masks = {number: person() for number in FRAMES}

    def damage(self, frames, circle=NOTCH, color=0):
        for frame in frames:
            self.masks[frame] = with_circle(self.masks[frame], circle, color)

    def open_masks(self, wanted=None):
        return MaskFolder(write_pictures(self.folder / "film/alpha", self.masks), wanted)

    def check(self, wanted=None):
        self.opened = self.open_masks(wanted)
        return check_outline(self.opened)

    def report(self, wanted=None):
        check = self.check(wanted)
        return "\n".join(report_lines("alpha", self.opened, check, True, False))

    def assert_faults(self, check, *expected):
        found = [(flash.worst.kind, flash.frames) for flash in check.faults]
        self.assertCountEqual(found, expected)


class FaultTest(OutlineTest):
    def test_a_calm_outline_has_no_faults(self):
        self.assertEqual(self.check().flashes, [])

    def test_finds_a_notch_of_one_frame_and_its_place(self):
        self.damage([24])
        check = self.check()
        self.assert_faults(check, ("missing", [24]))
        worst = check.faults[0].worst
        self.assertEqual(worst.box, (120, 390, 11, 21))
        self.assertAlmostEqual(worst.area, np.pi * 50, delta=25)
        self.assertEqual(worst.strength, 1)

    def test_finds_a_notch_of_two_frames_as_one_fault(self):
        self.damage([24, 25])
        self.assert_faults(self.check(), ("missing", [24, 25]))

    def test_a_notch_of_three_frames_is_not_found(self):
        self.damage([24, 25, 26])
        self.assertEqual(self.check().flashes, [])

    def test_finds_an_extra_patch_and_a_hole(self):
        self.damage([23], PATCH, 255)
        self.damage([26, 27], HOLE)
        self.assert_faults(self.check(), ("extra", [23]), ("missing", [26, 27]))

    def test_finds_a_finger_that_is_lost_for_one_frame(self):
        self.masks = {number: with_finger(mask, 60) for number, mask in self.masks.items()}
        self.masks[25] = person()
        self.assert_faults(self.check(), ("missing", [25]))

    def test_a_fault_that_changes_its_size_stays_one_fault(self):
        self.damage([24], ((120, 400), 12))
        self.damage([25], ((120, 400), 10))
        check = self.check()
        self.assert_faults(check, ("missing", [24, 25]))
        self.assertEqual(check.faults[0].worst.frame, 24)

    def test_a_fault_that_shrinks_a_lot_is_still_a_fault(self):
        self.damage([24], ((180, 400), 20))
        self.damage([25], ((180, 400), 10))
        check = self.check()
        self.assert_faults(check, ("missing", [24]))
        self.assertEqual([flash.frames for flash in check.possible_motions], [[25]])

    def test_two_places_in_neighboring_frames_are_two_faults(self):
        self.damage([24], PATCH, 255)
        self.damage([25], ((300, 400), 10), 255)
        self.assert_faults(self.check(), ("extra", [24]), ("extra", [25]))

    def test_the_most_visible_fault_comes_first(self):
        self.damage([22], ((60, 200), 6), 255)
        self.damage([24], ((60, 200), 20), 255)
        self.damage([26], ((60, 200), 12), 255)
        self.assertEqual([flash.frames for flash in self.check().faults], [[24], [26], [22]])

    def test_a_faint_fault_ranks_below_a_strong_one(self):
        self.damage([22], ((60, 200), 11), 130)
        self.damage([26], ((60, 200), 10), 255)
        self.assertEqual([flash.frames for flash in self.check().faults], [[26], [22]])

    def test_ignores_specks_and_thin_lines(self):
        self.masks = {number: person(scale=2) for number in FRAMES}
        self.masks[24] = with_circle(self.masks[24], ((60, 200), 1.5), 255, scale=2)
        self.masks[26][200:900, 40:42] = 255
        self.assertEqual(self.check().flashes, [])

    def test_the_same_fault_is_found_at_every_film_width(self):
        for scale in (0.5, 1, 2, 3, 4):
            with self.subTest(scale=scale):
                masks = {number: person(scale=scale) for number in range(5)}
                masks[1] = with_circle(masks[1], ((60, 200), 0.8), 255, scale)
                masks[3] = with_circle(masks[3], ((60, 200), 3), 255, scale)
                folder = write_pictures(self.folder / f"wide{scale}", masks)
                self.assert_faults(check_outline(MaskFolder(folder, None)), ("extra", [3]))


class SoftEdgeTest(OutlineTest):
    def test_finds_a_notch_in_a_soft_outline(self):
        self.damage([24])
        self.masks = {number: soften(mask) for number, mask in self.masks.items()}
        check = self.check()
        self.assert_faults(check, ("missing", [24]))
        self.assertLess(check.faults[0].worst.strength, 1)

    def test_ignores_a_place_that_is_hardly_wrong_in_one_of_two_frames(self):
        for colors in ((60, 150), (150, 60)):
            with self.subTest(colors=colors):
                masks = {number: person() for number in FRAMES}
                for frame, color in zip((24, 25), colors, strict=True):
                    masks[frame] = with_circle(masks[frame], HOLE, color)
                folder = write_pictures(self.folder / f"first{colors[0]}", masks)
                self.assertEqual(check_outline(MaskFolder(folder, None)).flashes, [])

    def test_ignores_a_soft_edge_that_flickers_a_little(self):
        for number in FRAMES:
            self.masks[number] = cv2.GaussianBlur(person(), (0, 0), 2 + number % 2)
        self.assertEqual(self.check().flashes, [])


class MotionTest(OutlineTest):
    def test_steady_motion_has_no_faults(self):
        self.masks = {number: person((number - 20) * 5) for number in FRAMES}
        self.assertEqual(self.check().faults, [])

    def test_finds_a_notch_in_a_moving_outline(self):
        self.masks = {number: person(number - 20, scale=2) for number in FRAMES}
        self.damage([24], ((244, 800), 24))
        self.damage([27, 28], ((490, 800), 24))
        self.assert_faults(self.check(), ("missing", [24]), ("missing", [27, 28]))

    def test_a_finger_that_moves_through_may_be_motion(self):
        for number in FRAMES:
            self.masks[number] = with_finger(person(), 10 + (number - 20) * 11)
        check = self.check()
        self.assertEqual(check.faults, [])
        self.assertGreater(len(check.possible_motions), 4)

    def test_a_finger_that_jumps_past_may_be_motion(self):
        for number in FRAMES:
            self.masks[number] = with_finger(person(), 10 + (number - 20) * 16)
        check = self.check()
        self.assertEqual(check.faults, [])
        self.assertGreater(len(check.possible_motions), 4)

    def test_a_narrow_finger_that_moves_by_half_its_width_may_be_motion(self):
        for number in FRAMES:
            self.masks[number] = person(scale=2)
            left = 40 + (number - 20) * 6
            self.masks[number][300:400, left : left + 12] = 255
        check = self.check()
        self.assertEqual(check.faults, [])
        self.assertGreater(len(check.possible_motions), 4)

    def test_a_small_thing_in_a_wide_film_may_be_motion(self):
        for number in FRAMES:
            self.masks[number] = person(scale=4)
            left = 40 + (number - 20) * 20
            self.masks[number][600:616, left : left + 16] = 255
        check = self.check()
        self.assertEqual(check.faults, [])
        self.assertGreater(len(check.possible_motions), 4)

    def test_a_notch_that_stays_for_two_frames_of_fast_motion_is_a_fault(self):
        self.masks = {number: person((number - 20) * 4) for number in FRAMES}
        self.damage([24, 25], ((142, 400), 14))
        check = self.check()
        self.assert_faults(check, ("missing", [24, 25]))
        self.assertTrue(check.faults[0].worst.may_be_motion)


class FilmTest(OutlineTest):
    def setUp(self):
        super().setUp()
        for number in FRAMES:
            self.masks[number] = with_finger(person(), 10 + (number - 20) * 11)
        self.film = {number: cv2.merge([person()] * 3) for number in FRAMES}

    def check_with_film(self):
        check = self.check()
        film = PictureFolder(write_pictures(self.folder / "frames", self.film))
        confirm_with_film(check, Film(film, self.opened), self.opened.runs)
        return check

    def test_a_change_of_the_mask_over_a_still_picture_is_a_fault(self):
        check = self.check_with_film()
        self.assertEqual(check.possible_motions, [])
        self.assertEqual({flash.worst.frame for flash in check.faults}, set(FRAMES[1:-1]))

    def test_a_change_of_the_mask_that_the_picture_shows_may_be_motion(self):
        self.film = {number: cv2.merge([mask] * 3) for number, mask in self.masks.items()}
        self.assertEqual(self.check_with_film().faults, [])

    def flicker_film(self, levels):
        gray = np.full((HEIGHT, WIDTH, 3), 100, np.uint8)
        self.film = {number: gray + levels * (number % 2) for number in FRAMES}

    def test_a_little_noise_of_the_film_counts_as_still(self):
        self.flicker_film(10)
        self.assertEqual(self.check_with_film().possible_motions, [])

    def test_a_moderate_change_of_the_film_does_not_count_as_still(self):
        self.flicker_film(25)
        self.assertEqual(self.check_with_film().faults, [])

    def test_only_the_place_itself_has_to_stand_still(self):
        shape = np.tri(40, dtype=bool)
        place = OddPlace(24, "extra", (10, 20, 40, 40), shape.sum(), 1, shape, True)
        still, changed = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        changed[20:60, 10:50][~shape] = 255
        self.assertEqual(change_in_place([still, changed, still], place), 0)

    def test_compares_each_place_with_its_own_frame(self):
        self.film = {number: cv2.merge([self.masks[min(max(number, 22), 25)]] * 3) for number in FRAMES}
        check = self.check_with_film()
        self.assertEqual({flash.worst.frame for flash in check.possible_motions}, {22, 23, 24, 25})
        self.assertEqual({flash.worst.frame for flash in check.faults}, {21, 26, 27, 28})

    def test_a_larger_film_fits_the_masks(self):
        self.film = {number: cv2.merge([cv2.resize(mask, (540, 960))] * 3) for number, mask in self.masks.items()}
        self.assertEqual(self.check_with_film().faults, [])

    def test_stops_when_the_film_has_other_proportions(self):
        self.film = {number: picture[:600] for number, picture in self.film.items()}
        self.assert_stops("the film is 360x600 and the masks are 360x640", self.check_with_film)

    def test_stops_when_the_film_lacks_a_frame(self):
        del self.film[24]
        self.assert_stops("has no frame 24", self.check_with_film)


class FrameNumberTest(OutlineTest):
    def test_masks_on_both_sides_of_a_gap_are_not_neighbors(self):
        self.damage([24, 25])
        del self.masks[26]
        report = self.report()
        self.assertEqual(check_outline(self.opened).flashes, [])
        self.assertIn("There is no mask for 26", report)
        self.assertIn("a neighbor is missing: 20, 25, 27, 29.", report)

    def test_finds_faults_on_both_sides_of_a_gap(self):
        self.damage([22, 28])
        del self.masks[25]
        self.assert_faults(self.check(), ("missing", [22]), ("missing", [28]))

    def test_the_first_and_last_frame_are_not_judged(self):
        self.damage([20, 29])
        report = self.report()
        self.assertEqual(check_outline(self.opened).flashes, [])
        self.assertIn("a neighbor is missing: 20, 29.", report)
        self.assertIn("in 8 judged frames", report)

    def test_finds_a_single_frame_next_to_the_first_and_last(self):
        self.damage([21, 28])
        self.assert_faults(self.check(), ("missing", [21]), ("missing", [28]))

    def test_checks_only_the_wanted_frames(self):
        self.damage([22, 27])
        self.assert_faults(self.check(range(25, 30)), ("missing", [27]))

    def test_stops_without_three_frames_in_a_row(self):
        self.masks = {number: person() for number in (1, 2, 4, 5, 7)}
        self.assert_stops("at least 3 masks with frame numbers in a row", self.check)

    def test_stops_when_a_wanted_frame_has_no_mask(self):
        self.assert_stops("has no frame 30–33", self.check, range(25, 34))

    def test_stops_when_a_mask_has_another_size(self):
        self.masks[24] = self.masks[24][:600]
        self.assert_stops("the mask of frame 24 is 360x600, the first one is 360x640", self.check)


class MaskReadingTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.mask = soften(person())

    def save(self, name, picture):
        path = self.folder / name
        picture.save(path)
        return path

    def test_reads_every_kind_of_gray_mask(self):
        gray = Image.fromarray(self.mask)
        pictures = {mode: gray.convert(mode) for mode in ("L", "LA", "RGB", "RGBA", "P")}
        pictures["16 bit"] = Image.fromarray(self.mask.astype(np.uint16) * 257)
        for name, picture in pictures.items():
            with self.subTest(name):
                np.testing.assert_array_equal(read_mask(self.save(f"{name}.png", picture)), self.mask)

    def test_reads_gray_masks_with_the_small_color_errors_of_encoding(self):
        for name in ("mask.jpg", "mask.webp"):
            with self.subTest(name):
                mask = read_mask(self.save(name, Image.fromarray(self.mask).convert("RGB")))
                self.assertLess(cv2.absdiff(mask, self.mask).mean(), 2)

    def test_stops_at_a_color_picture(self):
        for color in ((120, 90, 90), (90, 90, 120)):
            path = self.save("film.png", Image.new("RGB", (WIDTH, HEIGHT), color))
            self.assert_stops("film.png is a color picture, not a mask", read_mask, path)

    def test_stops_when_the_outline_is_only_in_the_transparency(self):
        cut_out = Image.new("RGBA", (WIDTH, HEIGHT), "white")
        cut_out.putalpha(Image.fromarray(self.mask))
        self.assert_stops("is transparent in places", read_mask, self.save("cut.png", cut_out))

    def test_stops_at_pictures_with_other_kinds_of_numbers(self):
        path = self.save("depth.tif", Image.fromarray(self.mask.astype(np.float32)))
        self.assert_stops("depth.tif is not an 8 or 16 bit picture", read_mask, path)


class LostMaskTest(OutlineTest):
    def test_names_a_mask_that_is_empty_or_full_in_one_frame(self):
        self.masks[23], self.masks[26] = EMPTY_MASK, FULL_MASK
        self.assert_faults(self.check(), ("mask is empty", [23]), ("mask is full", [26]))

    def test_an_empty_mask_is_one_fault_even_when_the_person_has_several_parts(self):
        self.masks = {number: with_finger(mask, 40) for number, mask in self.masks.items()}
        self.masks[24] = EMPTY_MASK
        self.assert_faults(self.check(), ("mask is empty", [24]))

    def test_an_empty_mask_during_fast_motion_is_still_a_fault(self):
        self.masks = {number: person((number - 25) * 12) for number in FRAMES}
        self.masks[24] = EMPTY_MASK
        self.assertIn(("mask is empty", [24]), [(flash.worst.kind, flash.frames) for flash in self.check().faults])

    def test_masks_that_are_all_empty_or_full_are_not_called_good(self):
        for mask in (EMPTY_MASK, FULL_MASK):
            with self.subTest(brightness=mask.max()):
                folder = write_pictures(self.folder / f"all{mask.max()}", dict.fromkeys(FRAMES, mask))
                masks = MaskFolder(folder, None)
                report = "\n".join(report_lines("all", masks, check_outline(masks), False, False))
                self.assertIn("Nothing was checked: no mask that can be judged", report)

    def test_a_few_outlines_among_empty_masks_are_hardly_a_check(self):
        for number in FRAMES[:7]:
            self.masks[number] = EMPTY_MASK
        report = self.report()
        self.assertIn("**The mask is empty in 20–26. Hardly checked: only 2 of 10 masks", report)

    def test_the_first_line_names_masks_that_stay_empty_or_full(self):
        for name, mask in (("empty", EMPTY_MASK), ("full", FULL_MASK)):
            with self.subTest(name):
                masks = {number: person() for number in FRAMES} | dict.fromkeys((23, 24, 25), mask)
                opened = MaskFolder(write_pictures(self.folder / name, masks), None)
                lines = report_lines(name, opened, check_outline(opened), False, False)
                expected = f"The mask is {name} in 23–25. No other place is wrong for only one or two frames, in 5"
                self.assertIn(expected, lines[2])


class ReportTest(OutlineTest):
    def test_says_how_many_frames_were_judged_when_nothing_is_wrong(self):
        self.assertIn("**No place is wrong for only one or two frames, in 8 judged frames.**", self.report())

    def test_counts_the_places_that_are_left_out_of_the_table(self):
        circles = [((15 + 20 * column, 20 + 20 * row), 6) for column in range(17) for row in range(2)]
        for circle in circles:
            self.damage([24], circle, 255)
        report = self.report()
        self.assertEqual(report.count("| 24 | extra |"), ROWS)
        self.assertIn(f"{len(circles)} places in 1 frame", report)
        self.assertIn(f"Left out here, less visible: {len(circles) - ROWS} places.", report)

    def test_places_that_may_be_motion_do_not_give_a_good_headline(self):
        for number in FRAMES:
            self.masks[number] = with_finger(person(), 10 + (number - 20) * 16)
        report = self.report()
        self.assertIn("**No certain fault, but 8 places to look at, see below.**", report)
        self.assertIn("Fast motion or a fault, because the outline around it moves too: 8 places.", report)
        self.assertIn("as `--film` to tell them apart", report)


class ContactSheetTest(OutlineTest):
    def test_shows_the_frame_before_the_worst_frame_and_the_frame_after(self):
        self.damage([24], ((180, 400), 20))
        self.damage([25], ((180, 400), 24))
        flash = self.check().faults[0]
        tiles = [np.asarray(tile) for tile in pictures_to_show(flash, self.opened, None)]
        centers = [tile[TILE // 2, TILE // 2].mean() for tile in tiles]
        self.assertEqual([center > 200 for center in centers], [True, False, True])
        marked = np.abs(tiles[1].astype(int) - MARK_COLOR).max(2) < 30
        self.assertGreater(marked.sum(), 200)
        self.assertEqual(choose_moments(flash), (0, 2, 3))

    def test_a_place_at_the_edge_of_the_picture_keeps_its_proportions(self):
        self.damage([24], ((0, 20), 12), 255)
        tile = np.asarray(pictures_to_show(self.check().faults[0], self.opened, None)[1])
        rows, columns = np.nonzero(tile.min(2) > 200)
        self.assertAlmostEqual(np.ptp(rows) / np.ptp(columns), 2, delta=0.3)


class CommandTest(OutlineTest):
    def write_masks(self):
        return write_pictures(self.folder / "film/alpha", self.masks)

    def test_writes_report_sheet_and_numbers_without_overwriting(self):
        self.damage([24, 25])
        masks = self.write_masks()
        film = write_pictures(self.folder / "film/frames", {n: cv2.merge([person()] * 3) for n in FRAMES})
        widths = []
        for name, options, used in (
            ("OUTLINE_alpha", (), None),
            ("OUTLINE_alpha_02", ("--film", film), film.relative_to(support.SCRATCH).as_posix()),
        ):
            text = support.run_successfully(support.run_tool("check_outline.py", masks, *options))
            self.assertIn("**Wrong for only one or two frames: 1 place in 2 frames. Look here first.**", text)
            self.assertIn("| 24–25 | missing | x 120 to 131, y 390 to 411 |", text)
            folder = self.folder / "review" / name
            self.assertIn((folder / "report.md").read_text(encoding="utf-8"), text)
            result = json.loads((folder / "outline.json").read_text(encoding="utf-8"))
            self.assertEqual([fault["frames"] for fault in result["faults"]], [[24, 25]])
            self.assertEqual(result["frames_not_judged"], [20, 29])
            self.assertEqual(result["film"], used)
            with Image.open(folder / "sheet.jpg") as sheet:
                widths.append(sheet.width)
        self.assertGreater(widths[1], 1.5 * widths[0])

    def test_asks_for_the_film_only_when_it_was_not_given(self):
        for number in FRAMES:
            self.masks[number] = with_finger(person(), 10 + (number - 20) * 16)
        masks = self.write_masks()
        film = write_pictures(self.folder / "film/frames", {n: cv2.merge([self.masks[n]] * 3) for n in FRAMES})
        for options, asks in (((), True), (("--film", film), False)):
            text = support.run_successfully(support.run_tool("check_outline.py", masks, *options))
            self.assertIn("Fast motion or a fault", text)
            self.assertEqual("as `--film` to tell them apart" in text, asks)

    def test_reads_a_film_video_with_its_own_first_frame(self):
        self.masks = {number - 20: person() for number in FRAMES}
        self.masks[4] = with_circle(person(), NOTCH, 0)
        masks = self.write_masks()
        video = support.PROJECT_FOLDER / support.small_clip("outline.mp4", 1, 10, "180x320")
        out = self.folder / "out"
        options = ("--film", video, "--out", out)
        support.run_successfully(support.run_tool("check_outline.py", masks, *options))
        self.assertTrue((out / "sheet.jpg").is_file())
        result = support.run_tool("check_outline.py", masks, *options, "--film-first-frame", 5)
        self.assertIn("has no frame 0–4", result.text)

    def test_writes_no_sheet_when_there_is_nothing_to_show(self):
        masks, out = self.write_masks(), self.folder / "out"
        text = support.run_successfully(support.run_tool("check_outline.py", masks, "--out", out))
        self.assertNotIn("sheet.jpg", text)
        self.assertEqual(sorted(path.name for path in out.iterdir()), ["outline.json", "report.md"])

    def test_stops_when_film_pictures_are_given_as_masks(self):
        pictures = np.random.default_rng(1).integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8)
        masks = write_pictures(self.folder / "film/frames", dict.fromkeys(FRAMES, pictures))
        result = support.run_tool("check_outline.py", masks)
        self.assertIn("is a color picture, not a mask", result.text)
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse((self.folder / "review").exists())

    def test_stops_when_the_masks_are_not_a_folder(self):
        result = support.run_tool("check_outline.py", self.folder / "nothing")
        self.assertIn("is not a folder of numbered masks", result.text)
        self.assertNotEqual(result.exit_code, 0)
