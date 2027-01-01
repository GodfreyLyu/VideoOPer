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
from shared.video_pictures import VideoPictures
from version_comparison.contact_sheet import CHANGE_COLOR, PROTECTED_COLOR, crop_square, draw_changes
from version_comparison.frame_choice import MOST_FRAMES, change_to_enlarge, choose_frames
from version_comparison.protected_areas import parse_protected_area, parse_protected_areas
from version_comparison.report import report_lines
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

    def test_stops_on_a_file_without_a_picture(self):
        """Lets FFmpeg write a sound file."""
        sound = self.folder / "tone.wav"
        run_ffmpeg("-f", "lavfi", "-i", "sine=duration=0.1", sound)
        self.assert_stops("has no picture", VideoPictures, sound, 0)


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
        picture = draw_changes(np.full((HEIGHT, WIDTH, 3), 100, np.uint8), changed, [mask_of(*HANDS) > 0])
        self.assertEqual(tuple(picture[5, 5]), CHANGE_COLOR)
        self.assertEqual(tuple(picture[59, 30]), PROTECTED_COLOR)
        self.assertEqual(tuple(picture[80, 40]), (35, 35, 35))

    def test_close_ups_stay_inside_the_picture(self):
        picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        for center in ((0, 0), (WIDTH - 1, HEIGHT - 1), (40, 80)):
            self.assertEqual(crop_square(picture, center, 20).shape, (20, 20, 3))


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

    def test_stops_when_a_version_is_missing(self):
        self.write_versions()
        result = support.run_tool("compare_versions.py", self.old, self.folder / "none.mp4")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("cannot find", result.text)
