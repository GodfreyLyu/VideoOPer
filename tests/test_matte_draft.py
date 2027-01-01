import contextlib
import io
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from PIL import Image

import support

from matte_draft import command_line
from matte_draft.contact_sheet import CUT_AWAY_COLOR, evenly_spaced, lay_matte_over, size_on_sheet, write_contact_sheet
from matte_draft.mask_coverage import Coverage, find_jumps, frames_with_nothing, measure_coverage
from matte_draft.mask_folder import folder_that_appears_complete, write_mask
from matte_draft.report import report_lines
from shared.errors import Stop
from shared.ffmpeg import run_ffmpeg
from shared.numbered_pictures import PictureFolder
from vision import foreground_matte
from vision.foreground_matte import find_foreground_mattes

SIZE = WIDTH, HEIGHT = 50, 90
RED_IS_FOREGROUND = """#!{python}
import sys
width, height = int(sys.argv[1]), int(sys.argv[2])
frames = 0
while len(pixels := sys.stdin.buffer.read(width * height * 3)) == width * height * 3:
    if frames == {frames_before_failure}:
        sys.stdout.buffer.write(pixels[:99])
        sys.exit("the stand-in gave up")
    sys.stdout.buffer.write(pixels[::3])
    sys.stdout.buffer.flush()
    frames += 1
"""


def picture_with_red(level, size=SIZE):
    picture = np.full((size[1], size[0], 3), 90, np.uint8)
    picture[..., 0] = 0
    picture[20:60, 10:40, 0] = level
    return picture


class StandInTest(support.TemporaryFolderTest, support.StopTest):
    def use_stand_in(self, frames_before_failure=-1):
        program = self.folder / "stand_in.py"
        text = RED_IS_FOREGROUND.format(python=sys.executable, frames_before_failure=frames_before_failure)
        program.write_text(text, encoding="utf-8")
        program.chmod(0o755)
        replaced = mock.patch.object(foreground_matte, "vision_program", return_value=str(program))
        replaced.start()
        self.addCleanup(replaced.stop)


class MattePipeTest(StandInTest):
    def start_mattes(self):
        programs = []
        start = foreground_matte.start_matting

        def start_and_remember(*arguments):
            programs.append(start(*arguments))
            return programs[0]

        with mock.patch.object(foreground_matte, "start_matting", start_and_remember):
            mattes = find_foreground_mattes([picture_with_red(9)] * 3, SIZE)
            next(mattes)
        return mattes, programs[0]

    def test_answers_every_picture_in_order_and_in_full_size(self):
        self.use_stand_in()
        levels = [10, 200, 30, 255, 0, 128]
        mattes = list(find_foreground_mattes(map(picture_with_red, levels), SIZE))
        self.assertEqual([int(matte[30, 20]) for matte in mattes], levels)
        self.assertEqual({matte.shape for matte in mattes}, {(HEIGHT, WIDTH)})
        self.assertEqual(mattes[1][19, 20], 0)

    def test_takes_pictures_that_are_views_into_others(self):
        self.use_stand_in()
        large = np.zeros((HEIGHT, 2 * WIDTH, 3), np.uint8)
        large[:, ::2] = picture_with_red(77)
        matte = next(find_foreground_mattes([large[:, ::2]], SIZE))
        self.assertEqual(matte[30, 20], 77)

    def test_asks_for_a_picture_only_when_it_is_needed(self):
        self.use_stand_in()
        asked = []
        pictures = (asked.append(level) or picture_with_red(level) for level in range(100))
        mattes = find_foreground_mattes(pictures, SIZE)
        next(mattes)
        next(mattes)
        self.assertEqual(asked, [0, 1])
        mattes.close()

    def test_a_large_picture_does_not_block_the_pipe(self):
        self.use_stand_in()
        size = 1200, 900
        pictures = [picture_with_red(level, size) for level in (40, 50)]
        found = []
        worker = threading.Thread(target=lambda: found.extend(find_foreground_mattes(pictures, size)), daemon=True)
        worker.start()
        worker.join(10)
        self.assertEqual([int(matte[30, 20]) for matte in found], [40, 50])

    def test_stops_with_the_reason_when_the_program_ends_within_a_mask(self):
        self.use_stand_in(frames_before_failure=2)
        pictures = [picture_with_red(9)] * 4
        self.assert_stops("the stand-in gave up", list, find_foreground_mattes(pictures, SIZE))

    def test_stops_when_the_system_ends_the_program(self):
        self.use_stand_in()
        mattes, program = self.start_mattes()
        program.kill()
        program.wait()
        self.assert_stops("it ended with code -9", next, mattes)

    def test_ends_the_program_when_the_reader_leaves_early(self):
        self.use_stand_in()
        mattes, program = self.start_mattes()
        mattes.close()
        self.assertIsNotNone(program.poll())


class MaskFolderTest(support.TemporaryFolderTest, support.StopTest):
    def test_the_folder_appears_only_when_it_is_complete(self):
        folder = self.folder / "new/masks"
        with folder_that_appears_complete(folder) as unfinished:
            write_mask(unfinished, 7, np.zeros((4, 4), np.uint8))
            self.assertFalse(folder.exists())
        self.assertEqual([path.name for path in folder.parent.rglob("*")], ["masks", "000007.png"])

    def test_nothing_stays_behind_after_a_failure(self):
        folder = self.folder / "masks"
        with self.assertRaises(Stop), folder_that_appears_complete(folder) as unfinished:
            write_mask(unfinished, 7, np.zeros((4, 4), np.uint8))
            raise Stop("half way")
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_stops_when_a_mask_cannot_be_written(self):
        write = (write_mask, self.folder / "missing", 7, np.zeros((4, 4), np.uint8))
        self.assert_stops("cannot write the mask of frame 7", *write)


class CoverageTest(support.unittest.TestCase):
    def coverages(self, *shares, first=10):
        return [Coverage(number, share) for number, share in enumerate(shares, first)]

    def report(self, coverages):
        return "\n".join(report_lines("film", SIZE, coverages))

    def test_measures_the_white_share_and_ignores_faint_gray(self):
        mask = np.zeros((10, 10), np.uint8)
        mask[:3], mask[3:5] = 128, 127
        self.assertEqual(measure_coverage(4, mask), Coverage(4, 0.3))

    def test_names_the_frames_after_a_jump(self):
        coverages = self.coverages(0.4, 0.401, 0.43, 0.43, 0.40)
        self.assertEqual([jump.frame for jump in find_jumps(coverages)], [12, 14])
        self.assertIn("2 frames: 12, 14. Most in frame 14, 7.0% of itself", self.report(coverages))

    def test_a_small_steady_change_is_no_jump(self):
        coverages = self.coverages(0.4, 0.4035, 0.407)
        self.assertEqual(find_jumps(coverages), [])
        text = self.report(coverages)
        self.assertIn("The covered area never changes by more than 1% of itself", text)
        self.assertNotIn("Compared", text)

    def test_says_how_many_pairs_were_compared_when_some_were_left_out(self):
        black_between = self.coverages(0.4, 0.4, 0, 0.1, 0.1)
        gap_between = [Coverage(number, share) for number, share in ((1, 0.4), (2, 0.4), (5, 0.1), (6, 0.1))]
        jump_after_the_gap = [*gap_between, Coverage(7, 0.2)]
        for coverages, result, compared in (
            (black_between, "never changes by more than 1%", "Compared 2 of 4 pairs"),
            (gap_between, "never changes by more than 1%", "Compared 2 of 3 pairs"),
            (jump_after_the_gap, "in 1 frame: 7.", "Compared 3 of 4 pairs"),
        ):
            line = next(line for line in report_lines("film", SIZE, coverages) if "covered area" in line)
            self.assertIn(result, line)
            self.assertIn(compared, line)

    def test_compares_only_frames_that_follow_each_other(self):
        coverages = [Coverage(number, share) for number, share in ((0, 0.2), (40, 0.6))]
        self.assertEqual(find_jumps(coverages), [])
        self.assertIn("were not looked for", self.report(coverages))

    def test_frames_with_nothing_are_named_first_and_not_as_jumps(self):
        coverages = self.coverages(0.4, 0, 0, 0.4, 0.4)
        self.assertEqual(frames_with_nothing(coverages), [11, 12])
        self.assertEqual(find_jumps(coverages), [])
        lines = report_lines("film", SIZE, coverages)
        self.assertIn("found nothing in 2 of 5 frames, so their masks are black: 11–12.", lines[2])
        self.assertIn("40.0% to 40.0% of the picture where something was found", "\n".join(lines))

    def test_says_so_when_nothing_was_found_at_all(self):
        text = self.report(self.coverages(0, 0))
        self.assertIn("found nothing in any frame", text)
        self.assertNotIn("covered area", text)
        self.assertNotIn("White covers", text)

    def test_never_calls_a_draft_finished(self):
        text = self.report(self.coverages(0.4, 0.4))
        self.assertIn("This is a first draft. Repair it by hand", text)
        self.assertIn("2 masks of 50x90, frames 10–11", text)


class ContactSheetTest(support.TemporaryFolderTest):
    def test_shows_every_frame_above_its_matte_and_marks_empty_ones(self):
        grays, frames, masks = {3: 50, 4: 150}, self.folder / "frames", self.folder / "masks"
        for folder in (frames, masks):
            folder.mkdir()
        for number, gray in grays.items():
            cv2.imwrite(str(frames / f"{number}.png"), np.full((HEIGHT, WIDTH, 3), gray, np.uint8))
            write_mask(masks, number, np.full((HEIGHT, WIDTH), 255 if number == 3 else 0, np.uint8))
        with mock.patch("matte_draft.contact_sheet.draw_text") as draw_text:
            write_contact_sheet(self.folder / "sheet.png", PictureFolder(frames), [3, 4], SIZE, masks, [4])
        self.assertEqual([call.args[2] for call in draw_text.mock_calls], ["Frame 3", "Frame 4: nothing found"])
        sheet = np.asarray(Image.open(self.folder / "sheet.png")).astype(int)
        top, bottom, left, right = 200, 800, 100, 417
        self.assertEqual([sheet[top, left, 0], sheet[top, right, 0], sheet[bottom, left, 0]], [50, 150, 50])
        self.assertGreater(sheet[bottom, right, 0] - sheet[bottom, right, 1], 150)

    def test_keeps_white_shows_black_as_pink_and_mixes_soft_edges(self):
        picture = np.full((1, 3, 3), 100, np.uint8)
        kept, edge, cut = lay_matte_over(picture, np.array([[255, 128, 0]], np.uint8))[0].astype(int)
        self.assertEqual(kept.tolist(), [100, 100, 100])
        self.assertTrue(np.all(np.abs(cut - (0.25 * 100 + 0.75 * np.array(CUT_AWAY_COLOR))) <= 1))
        self.assertTrue(np.all(np.abs(edge - (kept + cut) / 2) <= 1))

    def test_shows_evenly_spaced_frames_once(self):
        self.assertEqual(evenly_spaced(list(range(100, 201))), [100, 125, 150, 175, 200])
        self.assertEqual(evenly_spaced([7, 9]), [7, 9])

    def test_upright_and_wide_pictures_keep_their_shape(self):
        self.assertEqual(size_on_sheet((1080, 1920)), (315, 560))
        self.assertEqual(size_on_sheet((1620, 1080)), (560, 373))


class CommandTest(StandInTest):
    def write_film(self, pictures):
        folder = self.folder / "film/frames"
        folder.mkdir(parents=True)
        for number, picture in pictures.items():
            Image.fromarray(picture).save(folder / f"s{number}.png")
        return folder

    def draft(self, *arguments):
        printed = io.StringIO()
        command = ["draft_matte.py", *map(str, arguments)]
        with mock.patch.object(sys, "argv", command), contextlib.redirect_stdout(printed):
            command_line.run()
        return printed.getvalue()

    def test_writes_soft_gray_masks_named_by_frame_number(self):
        self.use_stand_in()
        film = self.write_film({9: picture_with_red(200), 10: picture_with_red(0), 11: picture_with_red(140)})
        text = self.draft(film, self.folder / "film/masks")
        masks = PictureFolder(self.folder / "film/masks")
        self.assertEqual(masks.numbers, [9, 10, 11])
        levels = []
        for file in masks.files.values():
            mask = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
            self.assertEqual((mask.shape, mask.dtype), ((HEIGHT, WIDTH), np.uint8))
            levels.append(int(mask[30, 20]))
        self.assertEqual(levels, [200, 0, 140])
        self.assertIn("found nothing in 1 of 3 frames, so their masks are black: 10.", text)

    def test_names_empty_frames_on_the_sheet(self):
        self.use_stand_in()
        film = self.write_film({9: picture_with_red(200), 10: picture_with_red(0)})
        with mock.patch("matte_draft.contact_sheet.draw_text") as draw_text:
            self.draft(film, self.folder / "film/masks")
        self.assertEqual([call.args[2] for call in draw_text.mock_calls], ["Frame 9", "Frame 10: nothing found"])

    def test_writes_report_and_sheet_without_overwriting(self):
        self.use_stand_in()
        film = self.write_film({number: picture_with_red(200) for number in range(3)})
        for name, folder in (("a", "MATTE_masks"), ("b", "MATTE_masks_02")):
            text = self.draft(film, self.folder / name / "masks", "--out", self.folder / "review/MATTE_masks")
            review = self.folder / "review" / folder
            self.assertIn((review / "report.md").read_text(encoding="utf-8"), text)
            with Image.open(review / "sheet.jpg") as sheet:
                self.assertGreater(sheet.width, 3 * 300)

    def test_reviews_go_one_level_above_the_masks(self):
        options = SimpleNamespace(out=None)
        folder = command_line.output_folder(options, self.folder / "film/masks_v1")
        self.assertEqual(folder, self.folder / "review/MATTE_masks_v1")

    def test_drafts_only_the_chosen_frames(self):
        self.use_stand_in()
        film = self.write_film({number: picture_with_red(200) for number in range(5)})
        self.draft(film, self.folder / "film/masks", "--frames", "2-3")
        self.assertEqual(PictureFolder(self.folder / "film/masks").numbers, [2, 3])
        arguments = (film, self.folder / "film/more", "--frames", "3-6")
        self.assert_stops("has no frame 5–6", self.draft, *arguments)

    def test_numbers_the_frames_of_a_video_from_the_given_one(self):
        """Lets FFmpeg write a short red video."""
        self.use_stand_in()
        video = self.folder / "film/red.mp4"
        video.parent.mkdir()
        run_ffmpeg("-f", "lavfi", "-i", "color=red:size=90x160:rate=10:duration=0.5", "-pix_fmt", "yuv420p", video)
        self.draft(video, self.folder / "film/masks", "--first-frame", 129, "--frames", "130-132")
        masks = PictureFolder(self.folder / "film/masks")
        self.assertEqual(masks.numbers, [130, 131, 132])
        self.assertGreater(next(masks.pictures([131])).min(), 200)

    def test_leaves_no_masks_behind_when_it_fails_half_way(self):
        self.use_stand_in(frames_before_failure=2)
        film = self.write_film({number: picture_with_red(200) for number in range(4)})
        self.assert_stops("the stand-in gave up", self.draft, film, self.folder / "film/masks")
        self.assertEqual([path.name for path in film.parent.iterdir()], ["frames"])
        self.assertFalse((self.folder / "review").exists())

    def test_leaves_no_masks_behind_when_a_picture_has_another_size(self):
        self.use_stand_in()
        film = self.write_film({0: picture_with_red(200), 1: picture_with_red(200, (HEIGHT, WIDTH + 20))})
        message = "picture 1 is 90x70, but picture 0 is 50x90"
        self.assert_stops(message, self.draft, film, self.folder / "film/masks")
        self.assertEqual([path.name for path in film.parent.iterdir()], ["frames"])

    def test_keeps_masks_that_were_repaired_by_hand(self):
        self.use_stand_in()
        film = self.write_film({0: picture_with_red(200)})
        masks = self.folder / "film/masks"
        masks.mkdir()
        (masks / "000000.png").write_bytes(b"repaired by hand")
        self.assert_stops("is not an empty folder", self.draft, film, masks)
        self.assertEqual((masks / "000000.png").read_bytes(), b"repaired by hand")


BALL_RADIUS = 60
UPPER_BALL, LOWER_BALL = (100, 90), (220, 290)


def overlap(mask, other):
    mask, other = mask > 127, other > 127
    return (mask & other).sum() / (mask | other).sum()


def picture_of_balls(*centers):
    picture = np.full((381, 323, 3), (200, 205, 190), np.uint8)
    for x, y in centers:
        cv2.circle(picture, (x, y), BALL_RADIUS, (200, 40, 30), -1, cv2.LINE_AA)
        cv2.circle(picture, (x - 20, y - 20), 15, (240, 150, 140), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(picture, (0, 0), 1)


def area_of_balls(*centers):
    area = np.zeros((381, 323), np.uint8)
    for center in centers:
        cv2.circle(area, center, BALL_RADIUS, 255, -1)
    return area


@support.needs_apple_vision
class AppleVisionTest(support.TemporaryFolderTest):
    def draft_film(self, pictures):
        frames, folder = self.folder / "film/frames", self.folder / "film/masks"
        frames.mkdir(parents=True)
        for number, picture in enumerate(pictures):
            Image.fromarray(picture).save(frames / f"{number}.png")
        text = support.run_successfully(support.run_tool("draft_matte.py", frames, folder))
        masks = PictureFolder(folder)
        return [mask[..., 0] for mask in masks.pictures(masks.numbers)], text

    def test_cuts_out_drawn_balls_and_leaves_an_empty_picture_black(self):
        one, both = (UPPER_BALL,), (UPPER_BALL, LOWER_BALL)
        black = np.zeros_like(picture_of_balls())
        masks, text = self.draft_film([picture_of_balls(*one), black, picture_of_balls(*both)])
        self.assertEqual({mask.shape for mask in masks}, {black.shape[:2]})
        self.assertGreater(overlap(masks[0], area_of_balls(*one)), 0.9)
        self.assertGreater(overlap(masks[2], area_of_balls(*both)), 0.9)
        self.assertEqual((masks[0].min(), masks[0].max(), masks[1].max()), (0, 255, 0))
        self.assertIn("found nothing in 1 of 3 frames", text)

    def test_soft_edges_have_as_many_dark_as_bright_levels(self):
        mask = self.draft_film([picture_of_balls(UPPER_BALL, LOWER_BALL)])[0][0]
        dark, bright = ((mask > 0) & (mask < 128)).sum(), ((mask > 127) & (mask < 255)).sum()
        self.assertGreater(bright, 0.6 * dark)
        self.assertGreater(dark, 0.6 * bright)
