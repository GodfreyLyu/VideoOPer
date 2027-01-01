import json
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

import support

from shared.ffmpeg import run_ffmpeg
from shared.frame_numbers import choose_frame_numbers, describe_numbers, parse_frame_range
from shared.numbered_pictures import PictureFolder
from shared.picture_difference import DifferenceRule
from shared.picture_place import PicturePlace
from shared.video_pictures import VideoPictures
from version_comparison.contact_sheet import (
    CHANGE_COLOR,
    PROTECTED_COLOR,
    UNCOVERED_COLOR,
    crop_square,
    draw_changes,
    mark_uncovered,
    pictures_to_show,
    write_contact_sheet,
)
from version_comparison.frame_choice import MOST_FRAMES, change_to_enlarge, choose_frames
from version_comparison.old_on_new import OldOnNew, place_old_on_new
from version_comparison.protected_areas import parse_protected_area, parse_protected_areas
from version_comparison.report import headline, report_lines
from version_comparison.version_changes import AreaChanges, FrameChange, VersionChanges, find_version_changes

WIDTH, HEIGHT = 90, 160
FRAMES = range(129, 135)
HANDS = (slice(60, 100), slice(20, 60))
HANDS_BOX = "20,60,60,100"
EXACT, ENCODED = DifferenceRule(is_exact=True), DifferenceRule(is_exact=False)


def film_pictures():
    random = np.random.default_rng(4)
    picture = cv2.resize(random.integers(40, 200, (20, 12, 3), np.uint8), (WIDTH, HEIGHT))
    picture = cv2.GaussianBlur(picture, (0, 0), 4)
    return {number: np.roll(picture, number, 1) for number in FRAMES}


def mask_of(*area):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    mask[area] = 255
    return mask


def write_pictures(folder, pictures, pattern="s{}.png"):
    folder.mkdir(parents=True)
    for number, picture in pictures.items():
        cv2.imwrite(str(folder / pattern.format(number)), picture)
    return folder


def frame_change(frame, largest_difference, changed_pixels=1):
    return FrameChange(frame, 100, changed_pixels, largest_difference, (5, 6), (5, 6, 1, 1))


class VersionTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.old_pictures, self.new_pictures = film_pictures(), film_pictures()

    def write_versions(self):
        self.old = write_pictures(self.folder / "film/old", self.old_pictures)
        self.new = write_pictures(self.folder / "film/new", self.new_pictures)

    def compare(self, *protected, rule=EXACT):
        self.write_versions()
        old, new = PictureFolder(self.old), PictureFolder(self.new)
        areas = parse_protected_areas(protected)
        return find_version_changes(old, new, choose_frame_numbers(old, new, None), areas, rule)


class ExactComparisonTest(VersionTest):
    def test_identical_versions_have_no_changes(self):
        changes = self.compare(f"hands={HANDS_BOX}")
        self.assertEqual((changes.whole_picture.changed, changes.damaged), ([], []))
        self.assertEqual(len(changes.protected[0].frames), len(FRAMES))

    def test_finds_one_pixel_that_differs_by_one_level(self):
        self.new_pictures[131][70, 30, 1] += 1
        changes = self.compare(f"hands={HANDS_BOX}")
        self.assertEqual(changes.damaged_frames, {131})
        worst = changes.damaged[0].worst
        self.assertEqual((worst.worst_place, worst.changed_pixels, worst.largest_difference), ((30, 70), 1, 1))

    def test_allows_changes_outside_the_protected_area(self):
        self.new_pictures[130][10:20, 5:25] //= 2
        changes = self.compare(f"hands={HANDS_BOX}")
        self.assertEqual(changes.damaged, [])
        self.assertEqual([change.box for change in changes.whole_picture.changed], [(5, 10, 20, 10)])

    def test_the_edge_of_the_protected_area_belongs_to_it(self):
        for number, column in ((129, 19), (130, 20), (131, 59), (132, 60)):
            self.new_pictures[number][80, column] += 9
        self.assertEqual(self.compare(f"hands={HANDS_BOX}").damaged_frames, {130, 131})

    def test_a_mask_for_each_frame_follows_the_hands(self):
        masks = {number: mask_of(HANDS[0], slice(number - 129, number - 119)) for number in FRAMES}
        folder = write_pictures(self.folder / "masks", masks, "hands_{}.png")
        for number in (129, 134):
            self.new_pictures[number][80, 2] += 9
        self.assertEqual(self.compare(f"hands={folder}").damaged_frames, {129})

    def test_one_mask_covers_all_frames(self):
        mask = self.folder / "hands.png"
        cv2.imwrite(str(mask), mask_of(*HANDS))
        for number in (129, 134):
            self.new_pictures[number][80, 30] += 9
        self.assertEqual(self.compare(f"hands={mask}").damaged_frames, {129, 134})

    def test_names_only_the_damaged_area(self):
        self.new_pictures[129][5, 5] += 9
        changes = self.compare(f"hands={HANDS_BOX}", "lamp=0,0,10,10")
        self.assertEqual([area.name for area in changes.damaged], ["lamp"])


class EncodedComparisonTest(VersionTest):
    def test_ignores_the_noise_of_encoding(self):
        noise = np.random.default_rng(1).integers(-6, 7, (HEIGHT, WIDTH, 3))
        self.new_pictures[130] = np.uint8(self.new_pictures[130] + noise)
        self.assertEqual(self.compare(f"hands={HANDS_BOX}", rule=ENCODED).whole_picture.changed, [])

    def test_finds_a_changed_block(self):
        self.new_pictures[130][HANDS] += 30
        self.assertEqual(self.compare(f"hands={HANDS_BOX}", rule=ENCODED).damaged_frames, {130})

    def test_finds_changes_in_an_area_that_is_thinner_than_a_block(self):
        self.new_pictures[130][60:100, 30:34] += 30
        self.assertEqual(self.compare("string=30,60,34,100", rule=ENCODED).damaged_frames, {130})

    def test_changes_next_to_the_area_do_not_reach_into_it(self):
        self.new_pictures[130][60:100, 60:80] += 50
        self.assertEqual(self.compare(f"hands={HANDS_BOX}", rule=ENCODED).damaged, [])


class MaskProblemTest(VersionTest):
    def test_stops_when_a_mask_is_empty_in_every_frame(self):
        folder = write_pictures(self.folder / "masks", dict.fromkeys(FRAMES, mask_of(slice(0), slice(0))))
        self.assert_stops("the mask of hands is empty in every frame", self.compare, f"hands={folder}")

    def test_lists_frames_with_an_empty_mask(self):
        masks = {number: mask_of(*HANDS) for number in FRAMES} | {132: mask_of(slice(0), slice(0))}
        folder = write_pictures(self.folder / "masks", masks)
        changes = self.compare(f"hands={folder}")
        self.assertEqual(changes.protected[0].frames_without_area, [132])
        self.assertIn("| hands | unchanged | | | 132 |", report_lines("old", "new", changes, EXACT))

    def test_stops_when_a_mask_is_missing_or_has_another_size(self):
        missing = write_pictures(self.folder / "missing", {number: mask_of(*HANDS) for number in FRAMES[1:]})
        small = write_pictures(self.folder / "small", {number: mask_of(*HANDS)[:80] for number in FRAMES})
        self.write_versions()
        old, new = PictureFolder(self.old), PictureFolder(self.new)
        for folder, message in ((missing, "has no frame 129"), (small, "90x80, the pictures are 90x160")):
            areas = [parse_protected_area(f"hands={folder}")]
            self.assert_stops(message, find_version_changes, old, new, list(FRAMES), areas, EXACT)

    def test_stops_when_a_box_leaves_the_picture_or_has_no_size(self):
        shape = (HEIGHT, WIDTH)
        for box in ("0,0,91,10", "0,0,10,161", "10,10,10,20", "20,10,10,20"):
            area = parse_protected_area(f"hands={box}")
            self.assert_stops("the box of hands is not within 90x160", area.in_frame, 129, shape)

    def test_explains_a_wrong_area(self):
        for text in ("hands", "=masks", "hands="):
            self.assert_stops("a protected area must look like", parse_protected_area, text)
        self.assert_stops("cannot find the mask", parse_protected_area, "hands=no/such/mask.png")
        self.assert_stops("its own name", parse_protected_areas, ["a=0,0,1,1", "a=1,1,2,2"])


class PictureFolderTest(VersionTest):
    def test_reads_colors_in_the_order_of_a_video(self):
        folder = write_pictures(self.folder / "red", {1: np.full((4, 4, 3), (0, 0, 255), np.uint8)})
        self.assertEqual(next(PictureFolder(folder).pictures([1]))[0, 0].tolist(), [255, 0, 0])

    def test_sorts_by_number_and_skips_other_files(self):
        folder = write_pictures(self.folder / "some", {10: mask_of(*HANDS), 9: mask_of(*HANDS)})
        (folder / "notes_3.txt").write_text("3", encoding="utf-8")
        cv2.imwrite(str(folder / "sheet.png"), mask_of(*HANDS))
        self.assertEqual(PictureFolder(folder).numbers, [9, 10])

    def test_only_lossless_pictures_are_compared_exactly(self):
        lossless = write_pictures(self.folder / "png", self.old_pictures)
        lossy = write_pictures(self.folder / "jpg", self.old_pictures, "s{}.jpg")
        self.assertEqual([PictureFolder(path).is_lossless for path in (lossless, lossy)], [True, False])

    def test_stops_on_unclear_folders(self):
        twice = write_pictures(self.folder / "twice", self.old_pictures)
        cv2.imwrite(str(twice / "129.png"), self.old_pictures[129])
        self.assert_stops("two pictures with the number 129", PictureFolder, twice)
        (self.folder / "empty").mkdir()
        self.assert_stops("has no numbered pictures", PictureFolder, self.folder / "empty")

    def test_stops_on_a_broken_picture(self):
        folder = write_pictures(self.folder / "broken", {})
        (folder / "s1.png").write_bytes(b"not a picture")
        self.assert_stops("cannot read the picture", list, PictureFolder(folder).pictures([1]))

    def test_stops_when_the_versions_differ_in_size(self):
        self.new_pictures[131] = self.new_pictures[131][:80]
        self.assert_stops("frame 131 is 90x160 in the old version and 90x80", self.compare)


class FrameNumbersTest(support.StopTest):
    def versions(self, old, new):
        return [SimpleNamespace(path=name, numbers=list(numbers)) for name, numbers in (("old", old), ("new", new))]

    def test_describes_ranges(self):
        self.assertEqual(describe_numbers([7, 1, 2, 3, 9]), "1–3, 7, 9")

    def test_reads_a_range(self):
        self.assertEqual(parse_frame_range("129-131"), range(129, 132))
        for text in ("129", "131-129", "a-b", "-5"):
            self.assert_stops("frames must look like", parse_frame_range, text)

    def test_compares_chosen_frames_of_versions_with_different_lengths(self):
        versions = self.versions(range(129, 279), range(863))
        self.assertEqual(choose_frame_numbers(*versions, range(129, 279)), list(range(129, 279)))
        self.assert_stops("old has no frame 0–128, 279–862", choose_frame_numbers, *versions, None)
        self.assert_stops("old has no frame 279", choose_frame_numbers, *versions, range(270, 280))


class VideoTest(VersionTest):
    def encode(self, folder, name):
        """Lets FFmpeg encode the numbered pictures as a video."""
        video = self.folder / name
        pictures = ("-start_number", FRAMES[0], "-i", folder / "s%d.png")
        colors = ("-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p", "-crf", "10")
        run_ffmpeg("-framerate", 30, *pictures, *colors, video)
        return VideoPictures(video, FRAMES[0])

    def test_numbers_the_frames_from_the_given_one(self):
        self.write_versions()
        video = self.encode(self.old, "old.mp4")
        self.assertEqual(video.numbers, list(FRAMES))
        self.assertEqual(len(list(video.pictures([131, 132]))), 2)

    def test_compares_a_video_with_its_frames(self):
        self.new_pictures[132][HANDS] += 50
        self.write_versions()
        frames, unchanged = PictureFolder(self.old), self.encode(self.old, "old.mp4")
        changed = self.encode(self.new, "new.mp4")
        areas = parse_protected_areas([f"hands={HANDS_BOX}"])
        found = [
            find_version_changes(frames, video, list(FRAMES), areas, ENCODED).damaged_frames
            for video in (unchanged, changed)
        ]
        self.assertEqual(found, [set(), {132}])

    def rotated_clip(self, degrees):
        """Lets FFmpeg write a clip and turns it."""
        upright, turned = self.folder / "upright.mp4", self.folder / f"turned_{degrees}.mp4"
        run_ffmpeg("-f", "lavfi", "-i", "testsrc=size=96x64:rate=10:duration=1", "-pix_fmt", "yuv420p", "-y", upright)
        support.turn_clip(upright, turned, degrees)
        return turned

    def test_reads_a_turned_video_like_split_video(self):
        for degrees, shape in ((90, (96, 64, 3)), (180, (64, 96, 3))):
            video, folder = self.rotated_clip(degrees), self.folder / f"frames_{degrees}"
            support.run_successfully(support.run_tool("split_video.py", video, folder))
            split = PictureFolder(folder)
            for numbers in (split.numbers, split.numbers[4:7]):
                decoded = list(VideoPictures(video, 0).pictures(numbers))
                self.assertEqual({picture.shape for picture in decoded}, {shape})
                np.testing.assert_array_equal(decoded, list(split.pictures(numbers)))

    def test_stops_on_a_file_without_a_picture(self):
        """Lets FFmpeg write a sound file."""
        sound = self.folder / "tone.wav"
        run_ffmpeg("-f", "lavfi", "-i", "sine=duration=0.1", sound)
        self.assert_stops("has no picture", VideoPictures, sound, 0)

    def test_stops_on_a_video_without_a_frame(self):
        damaged = support.PROJECT_FOLDER / support.clip_without_frames("damaged.mp4")
        self.assert_stops("has no picture", VideoPictures, damaged, 0)


class FrameChoiceTest(support.unittest.TestCase):
    def changes(self, whole, protected=()):
        return VersionChanges(AreaChanges("whole picture", whole), [AreaChanges("hands", list(protected))])

    def test_always_shows_the_worst_damage(self):
        whole = [frame_change(number, 200) for number in range(100)]
        changes = self.changes(whole, [frame_change(41, 1), frame_change(42, 3)])
        frames = choose_frames(changes, list(range(100)))
        self.assertIn(42, frames)
        self.assertEqual(len(frames), MOST_FRAMES)
        self.assertGreaterEqual(min(np.diff(frames)), 10)

    def test_shows_evenly_spaced_frames_without_changes(self):
        self.assertEqual(choose_frames(self.changes([]), list(range(100))), [0, 25, 50, 74, 99])
        self.assertEqual(choose_frames(self.changes([]), [7]), [7])

    def test_enlarges_damage_before_other_changes(self):
        damage, other = frame_change(3, 1), frame_change(3, 200)
        changes = self.changes([other, frame_change(4, 9)], [damage])
        self.assertIs(change_to_enlarge(changes, 3), damage)
        self.assertEqual(change_to_enlarge(changes, 4).largest_difference, 9)
        self.assertIsNone(change_to_enlarge(changes, 5))


class ContactSheetTest(support.unittest.TestCase):
    def test_draws_changes_and_the_outline_of_protected_areas(self):
        changed = mask_of(slice(5, 6), slice(5, 6)) > 0
        gray, covered = np.full((HEIGHT, WIDTH, 3), 100, np.uint8), np.ones((HEIGHT, WIDTH), bool)
        picture = draw_changes(gray, changed, [mask_of(*HANDS) > 0], covered)
        self.assertEqual(tuple(picture[5, 5]), CHANGE_COLOR)
        self.assertEqual(tuple(picture[59, 30]), PROTECTED_COLOR)
        self.assertEqual(tuple(picture[80, 40]), (35, 35, 35))

    def test_close_ups_stay_inside_the_picture(self):
        picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        for center in ((0, 0), (WIDTH - 1, HEIGHT - 1), (40, 80)):
            self.assertEqual(crop_square(picture, center, 20).shape, (20, 20, 3))


def moved(picture, left, top, size=(WIDTH, HEIGHT), around=7):
    width, height = size
    new = np.full((height, width, 3), around, np.uint8)
    old_height, old_width = picture.shape[:2]
    columns = slice(max(0, left), min(width, left + old_width))
    rows = slice(max(0, top), min(height, top + old_height))
    new[rows, columns] = picture[rows.start - top : rows.stop - top, columns.start - left : columns.stop - left]
    return new


def sharp_pictures():
    random = np.random.default_rng(7)
    picture = cv2.resize(random.integers(20, 230, (120, 160, 3), np.uint8), (480, 360), interpolation=cv2.INTER_CUBIC)
    return {number: np.roll(picture, 3 * number, 1) for number in FRAMES}


class PlacedTest(VersionTest):
    def move_new_pictures(self, left, top, **options):
        self.new_pictures = {
            number: moved(picture, left, top, **options) for number, picture in film_pictures().items()
        }

    def place(self, left, top, width=WIDTH):
        old_size = self.old_pictures[129].shape[1::-1]
        new_size = self.new_pictures[129].shape[1::-1]
        return place_old_on_new(PicturePlace(left, top, width), old_size, new_size)

    def compare_placed(self, place, *protected, rule=EXACT):
        self.write_versions()
        old, new = PictureFolder(self.old), PictureFolder(self.new)
        areas = parse_protected_areas(protected)
        return find_version_changes(old, new, list(FRAMES), areas, rule, place)


class MovedPictureTest(PlacedTest):
    def test_a_moved_picture_is_compared_exactly(self):
        self.move_new_pictures(0, 28)
        self.new_pictures[131][98, 30, 1] += 1
        changes = self.compare_placed(self.place(0, 28), f"hands={HANDS_BOX}")
        worst = changes.damaged[0].worst
        self.assertEqual((worst.frame, worst.worst_place, worst.changed_pixels), (131, (30, 98), 1))
        self.assertEqual([change.frame for change in changes.whole_picture.changed], [131])

    def test_moves_to_the_left_and_up_with_negative_numbers(self):
        self.move_new_pictures(-13, -21)
        changes = self.compare_placed(self.place(-13, -21), "hands=0,40,40,80")
        self.assertEqual((changes.whole_picture.changed, changes.partly_covered), ([], []))
        self.assertEqual(changes.whole_picture.frames[0].area_pixels, (WIDTH - 13) * (HEIGHT - 21))

    def test_lays_the_old_picture_on_a_new_one_of_another_size(self):
        self.move_new_pictures(11, 5, size=(120, 150))
        changes = self.compare_placed(self.place(11, 5), "hands=20,60,60,100")
        self.assertEqual(changes.whole_picture.changed, [])
        self.assertEqual(changes.whole_picture.frames[0].area_pixels, WIDTH * 145)
        self.assertEqual(changes.old_on_new.covered_box, (11, 5, 101, 150))

    def test_what_is_not_covered_is_never_called_unchanged(self):
        self.move_new_pictures(0, 80)
        self.new_pictures[130][70, 30] = 255
        changes = self.compare_placed(self.place(0, 80), "lamp=0,90,10,100", f"hands={HANDS_BOX}")
        self.assertEqual(changes.damaged, [])
        self.assertEqual([area.name for area in changes.partly_covered], ["hands"])
        self.assertEqual(changes.protected[1].uncovered, dict.fromkeys(FRAMES, 40 * 20))
        self.assertEqual(changes.protected[1].least_covered, (800, 1600))
        self.assertEqual(
            headline(changes),
            "**Not proven: the old picture does not cover all of: hands. No change was found in what could be compared.**",
        )
        text = "\n".join(report_lines("old", "new", changes, EXACT))
        self.assertIn(
            "| hands | **partly checked**, no change found | | | none | frames 129–134, at worst 800 of 1600", text
        )
        self.assertIn("| lamp | unchanged | | | none | none |", text)
        self.assertIn("50% of the new picture, x 0 to 90 and y 80 to 160. The rest is not compared", text)
        self.assertIn("Where they can be compared, the two versions show the same picture", text)
        self.assertNotIn("Every protected area is unchanged", text)

    def test_unscaled_encoded_pictures_keep_the_rule_of_encoding(self):
        self.move_new_pictures(0, 28)
        changes = self.compare_placed(self.place(0, 28), rule=ENCODED)
        text = "\n".join(report_lines("old", "new", changes, ENCODED))
        self.assertIn("- Encoded pictures: encoding alone changes every pixel", text)
        self.assertNotIn("Scaled old picture", text)

    def test_says_that_damage_is_only_partly_checked(self):
        self.move_new_pictures(0, 80)
        self.new_pictures[130][90, 30] += 9
        changes = self.compare_placed(self.place(0, 80), f"hands={HANDS_BOX}")
        self.assertIn("Changed although protected: hands", headline(changes))
        self.assertIn("does not cover all of: hands", headline(changes))

    def test_names_the_frames_in_which_an_area_leaves_the_covered_part(self):
        masks = {number: mask_of(slice(70, 100), slice(20, 60)) for number in FRAMES}
        masks |= {132: mask_of(slice(30, 50), slice(20, 60)), 133: mask_of(slice(0), slice(0))}
        folder = write_pictures(self.folder / "masks", masks)
        self.move_new_pictures(0, 60)
        changes = self.compare_placed(self.place(0, 60), f"hands={folder}")
        self.assertEqual(changes.protected[0].uncovered, {132: 800})
        self.assertEqual(changes.protected[0].least_covered, (800, 800))
        self.assertEqual(changes.protected[0].frames_without_area, [133])
        self.assertIn(
            "| 133 | frames 132, at worst 800 of 800 pixels |", "\n".join(report_lines("a", "b", changes, EXACT))
        )

    def test_counts_the_frame_in_which_the_least_of_an_area_is_covered(self):
        masks = {number: mask_of(slice(50, 70), slice(20, 60)) for number in FRAMES}
        masks[130] = mask_of(slice(20, 70), slice(20, 60))
        masks[131] = mask_of(slice(0, HEIGHT), slice(20, 60))
        folder = write_pictures(self.folder / "masks", masks)
        self.move_new_pictures(0, 60)
        changes = self.compare_placed(self.place(0, 60), f"hands={folder}")
        self.assertEqual(changes.protected[0].least_covered, (1600, 2000))

    def test_the_sheet_neither_compares_nor_hides_what_is_not_covered(self):
        self.move_new_pictures(0, 80)
        self.write_versions()
        old, new, place = PictureFolder(self.old), PictureFolder(self.new), self.place(0, 80)
        pictures = pictures_to_show(old, new, 129, [], EXACT, place)
        stripes = [(picture[:80] == UNCOVERED_COLOR).all(2).mean() for picture in pictures]
        self.assertEqual([share > 0.4 for share in stripes], [True, False, True])
        self.assertFalse((pictures[2] == CHANGE_COLOR).all(2).any())
        np.testing.assert_array_equal(pictures[0][80:], self.old_pictures[129][:80][:, :, ::-1])

    def test_the_legend_explains_the_stripes_only_when_there_are_some(self):
        self.write_versions()
        old, new = PictureFolder(self.old), PictureFolder(self.new)
        legends = []
        for name, place in (("same", None), ("whole", self.place(0, 0)), ("part", self.place(0, 80))):
            changes = find_version_changes(old, new, list(FRAMES), [], EXACT, place)
            write_contact_sheet(self.folder / f"{name}.png", old, new, list(FRAMES), [], changes, EXACT)
            with Image.open(self.folder / f"{name}.png") as sheet:
                legends.append(np.asarray(sheet.crop((0, 70, 200, 100))).copy())
        np.testing.assert_array_equal(legends[0], legends[1])
        self.assertFalse(np.array_equal(legends[0], legends[2]))

    def test_stops_when_an_area_is_not_covered_in_any_frame(self):
        self.move_new_pictures(0, 110)
        place = self.place(0, 110)
        message = "does not reach hands in any frame"
        self.assert_stops(message, self.compare_placed, place, f"hands={HANDS_BOX}")

    def test_stops_when_the_old_picture_misses_the_new_one(self):
        for left, top in ((WIDTH, 0), (-WIDTH, 0), (0, HEIGHT), (0, -HEIGHT)):
            self.assert_stops("outside the new picture of 90x160", self.place, left, top)
        self.assertEqual(self.place(WIDTH - 1, HEIGHT - 1).covered.sum(), 1)

    def test_stops_when_a_later_frame_has_another_size(self):
        place = self.place(0, 0)
        self.old_pictures[132] = self.old_pictures[132][:80]
        self.assert_stops("frame 132 of the old version is 90x80, not 90x160", self.compare_placed, place)

    def test_stops_when_a_later_new_frame_has_another_size(self):
        place = self.place(0, 0)
        self.new_pictures[133] = self.new_pictures[133][:80]
        self.assert_stops("frame 133 of the new version is 90x80, not 90x160", self.compare_placed, place)

    def test_never_rounds_the_covered_share_up_to_all(self):
        almost = OldOnNew(PicturePlace(0, 0, 4000), (4000, 3999), (4000, 4000))
        changes = VersionChanges(AreaChanges("whole picture", []), [], almost)
        text = "\n".join(report_lines("a", "b", changes, EXACT))
        self.assertIn("It covers 99.9% of the new picture", text)
        whole = OldOnNew(PicturePlace(0, 0, 40), (40, 40), (40, 40))
        changes = VersionChanges(AreaChanges("whole picture", []), [], whole)
        self.assertIn("It covers all of the new picture", "\n".join(report_lines("a", "b", changes, EXACT)))

    def test_marks_only_what_is_not_covered(self):
        covered = np.zeros((HEIGHT, WIDTH), bool)
        covered[80:] = True
        marked = mark_uncovered(np.zeros((HEIGHT, WIDTH, 3), np.uint8), covered)
        self.assertEqual(marked[80:].max(), 0)
        striped = (marked[:80] == UNCOVERED_COLOR).all(2).mean()
        self.assertAlmostEqual(striped, 0.5, delta=0.1)
        self.assertEqual(int((marked[:80] == 0).all(2).sum()), int(80 * WIDTH * (1 - striped)))


class ScaledPictureTest(PlacedTest):
    def scale_new_pictures(self, width, shift=0.0, interpolation=cv2.INTER_AREA):
        self.old_pictures = sharp_pictures()
        size = (width, round(width * 3 / 4))
        motion = np.float32([[1, 0, shift], [0, 1, 0]])
        self.new_pictures = {}
        for number, picture in self.old_pictures.items():
            scaled = cv2.resize(picture, size, interpolation=interpolation)
            scaled = cv2.warpAffine(scaled, motion, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            self.new_pictures[number] = moved(scaled, 10, 20, size=(width + 20, size[1] + 40))

    def changed_frames(self, width):
        changes = self.compare_placed(self.place(10, 20, width), rule=ENCODED)
        return len(changes.whole_picture.changed)

    def test_resampling_alone_is_no_change(self):
        for width, interpolation in ((213, cv2.INTER_AREA), (384, cv2.INTER_LINEAR), (720, cv2.INTER_CUBIC)):
            self.scale_new_pictures(width, interpolation=interpolation)
            self.assertEqual(self.changed_frames(width), 0, width)
            self.folder = self.folder / str(width)

    def test_finds_a_scaled_picture_that_sits_one_pixel_off(self):
        self.scale_new_pictures(213, shift=1.0)
        self.assertEqual(self.changed_frames(213), len(FRAMES))

    def test_rounds_a_height_between_two_pixels(self):
        place = OldOnNew(PicturePlace(0, 0, 100), (161, 91), (100, 100))
        self.assertEqual((place.placed_size, place.is_scaled), ((100, 57), True))
        self.assertFalse(OldOnNew(PicturePlace(3, 4, 161), (161, 91), (200, 100)).is_scaled)
        self.assertEqual(OldOnNew(PicturePlace(0, 0, 1), (1000, 100), (9, 9)).placed_size, (1, 1))


class CommandTest(VersionTest):
    def run_comparison(self, *arguments):
        return support.run_tool("compare_versions.py", self.old, self.new, *arguments)

    def test_writes_report_numbers_and_sheet_without_overwriting(self):
        self.new_pictures[131][70, 30] += 40
        self.write_versions()
        for name in ("VERSIONS_new", "VERSIONS_new_02"):
            text = support.run_successfully(self.run_comparison("--protect", f"hands={HANDS_BOX}"))
            self.assertIn("Changed although protected: hands", text)
            self.assertIn("40 levels in frame 131 at (30, 70)", text)
            folder = self.folder / "review" / name
            self.assertIn((folder / "report.md").read_text(encoding="utf-8"), text)
        result = json.loads((folder / "versions.json").read_text(encoding="utf-8"))
        self.assertTrue(result["lossless"])
        self.assertEqual([change["frame"] for change in result["protected"][0]["changed_frames"]], [131])
        self.assertIn(131, result["sheet_frames"])
        with Image.open(folder / "sheet.jpg") as sheet:
            self.assertGreater(sheet.width, sheet.height / 2)

    def test_compares_only_the_chosen_frames(self):
        self.new_pictures[131][70, 30] += 40
        self.write_versions()
        out = self.folder / "out"
        options = ("--protect", f"hands={HANDS_BOX}", "--frames", "132-134", "--out", out)
        self.assertIn("unchanged in all 3 frames", support.run_successfully(self.run_comparison(*options)))
        self.assertTrue((out / "report.md").is_file())

    def test_lists_changes_without_a_protected_area(self):
        self.write_versions()
        text = support.run_successfully(self.run_comparison())
        self.assertIn("No protected area was given", text)
        self.assertIn("same picture in every frame", text)

    def test_compares_a_moved_picture_and_marks_what_it_does_not_cover(self):
        self.new_pictures = {number: moved(picture, -10, 40) for number, picture in self.old_pictures.items()}
        self.write_versions()
        options = ("--old-at=-10,40,90", "--protect", "hands=0,50,60,100")
        text = support.run_successfully(self.run_comparison(*options))
        self.assertIn("**Every protected area is unchanged in all 6 frames.**", text)
        self.assertIn("It covers 66.6% of the new picture, x 0 to 80 and y 40 to 160", text)
        self.assertIn("not scaled, with its left top corner at (-10, 40)", text)
        self.assertIn("a single pixel that differs by one level counts", text)
        folder = self.folder / "review/VERSIONS_new"
        result = json.loads((folder / "versions.json").read_text(encoding="utf-8"))
        self.assertEqual(result["old_at"], {"left": -10, "top": 40, "width": 90})
        self.assertEqual((result["lossless"], result["old_scaled"]), (True, False))
        self.assertEqual(result["protected"][0]["frames_not_fully_covered"], [])
        with Image.open(folder / "sheet.jpg") as sheet:
            striped = np.abs(np.asarray(sheet, int) - UNCOVERED_COLOR).max(2) < 30
        self.assertGreater(striped.sum(), 5000)

    def test_writes_how_much_of_an_area_could_be_compared(self):
        self.new_pictures = {number: moved(picture, -10, 40) for number, picture in self.old_pictures.items()}
        self.write_versions()
        support.run_successfully(self.run_comparison("--old-at=-10,40,90", "--protect", "hands=0,20,60,100"))
        result = json.loads((self.folder / "review/VERSIONS_new/versions.json").read_text(encoding="utf-8"))
        self.assertEqual(
            result["protected"][0]["frames_not_fully_covered"],
            [{"frame": number, "pixels_not_covered": 1200, "pixels_compared": 3600} for number in FRAMES],
        )
        self.assertEqual((result["covered_box"], result["covered_share"]), ([0, 40, 80, 160], 0.666667))

    def test_scaled_pictures_are_not_compared_exactly(self):
        self.new_pictures = {
            number: cv2.resize(picture, (45, 80), interpolation=cv2.INTER_AREA)
            for number, picture in self.old_pictures.items()
        }
        self.write_versions()
        text = support.run_successfully(self.run_comparison("--old-at", "0,0,45"))
        self.assertIn("scaled to 45x80", text)
        self.assertIn("Scaled old picture: scaling alone changes every pixel", text)
        result = json.loads((self.folder / "review/VERSIONS_new/versions.json").read_text(encoding="utf-8"))
        self.assertEqual((result["lossless"], result["largest_difference_allowed"]), (False, 12))

    def test_writes_nothing_about_places_without_old_at(self):
        self.write_versions()
        text = support.run_successfully(self.run_comparison("--protect", f"hands={HANDS_BOX}"))
        self.assertNotIn("cover", text)
        result = json.loads((self.folder / "review/VERSIONS_new/versions.json").read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(result),
            sorted(
                ["old", "new", "frames", "frame_count", "lossless", "largest_difference_allowed", "protected"]
                + ["whole_picture", "sheet_frames"]
            ),
        )
        self.assertEqual(sorted(result["protected"][0]), ["changed_frames", "frames_with_empty_mask", "name"])

    def test_hints_at_old_at_when_the_sizes_differ(self):
        self.new_pictures = {number: picture[:80] for number, picture in self.new_pictures.items()}
        self.write_versions()
        result = self.run_comparison()
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("--old-at left,top,width", result.text)

    def test_explains_a_wrong_place(self):
        self.write_versions()
        result = self.run_comparison("--old-at", "0,0")
        self.assertIn("the place of the old picture must be left,top,width", result.text)

    def test_stops_when_a_version_is_missing(self):
        self.write_versions()
        result = support.run_tool("compare_versions.py", self.old, self.folder / "none.mp4")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("cannot find", result.text)
