import json
import re
import sys
from fractions import Fraction
from unittest import mock

import cv2
import numpy as np

import support

from shared.ffmpeg import FrameTicks, call_ffmpeg, probe_media, read_frame_ticks, run_ffmpeg
from shared.numbered_pictures import PictureFolder
from shared.picture_difference import DifferenceRule
from shared.video_colors import RGB_TO_BT709, to_rgb
from shared.video_decoding import decode_pictures
from silent_export.film_check import check_film, check_stream
from silent_export.film_export import export_film, keep_film
from silent_export.film_pictures import film_frame_numbers
from silent_export.film_times import FilmTimes, parse_frame_rate, times_at_frame_rate, times_of_source
from silent_export.frame_names import name_frames
from silent_export.h264_encoding import encode_film
from silent_export.report import report_lines

WIDTH, HEIGHT = 64, 96
RULE = DifferenceRule(is_exact=False)
UNEVEN_TIMES = "100+N*20-gte(N\\,3)-gte(N\\,8)"
TO_BT601 = RGB_TO_BT709.replace("out_color_matrix=bt709", "out_color_matrix=bt601")
SQUARE_STREAM = {"codec": "h264", "pix": "yuv420p", "size": (WIDTH, HEIGHT), "sar": "1:1"}
BT709 = {"range": "tv", "matrix": "bt709", "primaries": "bt709", "transfer": "bt709"}
USUAL_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder", "handler_name", "vendor_id"}


def moving_picture(number):
    texture = cv2.resize(np.random.default_rng(3).integers(40, 200, (12, 8), np.uint8), (WIDTH, HEIGHT))
    picture = cv2.cvtColor(cv2.GaussianBlur(texture, (0, 0), 2), cv2.COLOR_GRAY2BGR)
    return np.roll(picture, 5 * number, 1)


def lying_picture(number):
    return moving_picture(number).transpose(1, 0, 2)


def turned_left(picture):
    return lambda number: np.rot90(picture(number))


def slowly_moving_picture(number):
    picture = np.full((HEIGHT, WIDTH, 3), 100, np.uint8)
    picture[20:60, 4 * number : 4 * number + 4] = 120
    return picture


def colored_lettering(number):
    picture = np.zeros((HEIGHT * 2, WIDTH * 4, 3), np.uint8)
    titles = (((255, 255, 255), (0, 0, 255)), ((255, 255, 255), (255, 0, 0)), ((0, 255, 255), (255, 0, 0)))
    for row, (color, background) in enumerate(titles):
        picture[row * 64 : row * 64 + 64] = background
        cv2.putText(picture, "Guitar 2027", (8 + 2 * number, 40 + row * 64), 0, 1, color, 1, cv2.LINE_AA)
    return picture


def flat_colors(number):
    colors = np.array([(0, 0, 255), (0, 255, 0), (255, 0, 0), (200, 200, 200)], np.uint8)
    return np.repeat(np.repeat(colors[None], HEIGHT, 0), WIDTH // 4, 1)


def write_pictures(folder, numbers, picture=moving_picture):
    folder.mkdir()
    for number in numbers:
        cv2.imwrite(str(folder / f"{number:04d}.png"), picture(number))
    return PictureFolder(folder)


def swap_pictures(pictures, first, second):
    spare = pictures.path / "spare"
    pictures.files[first].rename(spare)
    pictures.files[second].rename(pictures.files[first])
    spare.rename(pictures.files[second])


def encode_uneven_source(path, frame_count=14):
    """Lets FFmpeg encode a video that starts late and has frames of uneven length."""
    picture = ("-f", "lavfi", "-i", "testsrc=size=32x32:rate=30", "-frames:v", frame_count)
    timing = ("-vf", f"settb=1/600,setpts={UNEVEN_TIMES}", "-fps_mode", "passthrough", "-enc_time_base", "1/600")
    last = f"setts=duration=if(eq(N\\,{frame_count - 1})\\,7\\,DURATION)"
    codec = ("-video_track_timescale", "600", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-bsf:v", last)
    run_ffmpeg(*picture, *timing, *codec, path)
    return path


def shown_lengths(film):
    ticks = read_frame_ticks(film)
    return [ticks.shown_for(frame) * ticks.time_base for frame in range(len(ticks.times))]


def ticks_of_600(*lengths):
    return [Fraction(length, 600) for length in lengths]


class FilmTest(support.TemporaryFolderTest, support.StopTest):
    def export(self, pictures, times, numbers=None, name="film.mp4"):
        numbers = numbers or pictures.numbers
        result = export_film(self.folder / name, pictures, numbers, times, RULE)
        self.assertEqual(result.problems, [])
        return self.folder / name

    def check(self, film, pictures, times):
        return check_film(film, pictures, pictures.numbers, times, RULE)


class SourceTimesTest(FilmTest):
    def setUp(self):
        super().setUp()
        self.source = encode_uneven_source(self.folder / "source.mp4")
        self.pictures = write_pictures(self.folder / "pictures", range(14))

    def export_frames(self, numbers):
        film = self.export(self.pictures, times_of_source(self.source, numbers), numbers)
        self.assertEqual(read_frame_ticks(film).times[0], 0)
        return shown_lengths(film)

    def test_every_frame_lasts_as_long_as_in_the_source(self):
        lengths = self.export_frames(list(range(14)))
        self.assertEqual(lengths, ticks_of_600(20, 20, 19, 20, 20, 20, 20, 19, 20, 20, 20, 20, 20, 7))

    def test_a_film_of_a_later_range_starts_at_zero(self):
        self.assertEqual(self.export_frames(list(range(7, 11))), ticks_of_600(19, 20, 20, 20))

    def test_stops_when_the_source_lacks_a_frame(self):
        self.assert_stops("has no frame 14–15", times_of_source, self.source, list(range(12, 16)))

    def test_reports_wrong_times_in_a_film_at_a_constant_rate(self):
        film = self.export(self.pictures, times_at_frame_rate(Fraction(30), 14))
        result = self.check(film, self.pictures, times_of_source(self.source, self.pictures.numbers))
        self.assertEqual(result.wrong_starts, list(range(3, 14)))
        self.assertEqual(result.wrong_lengths, [2, 7, 13])
        self.assertIn("wrong start time in frame 3–13", result.problems)
        self.assertIn("wrong duration in frame 2, 7, 13", result.problems)

    def test_accepts_uneven_durations_that_meet_at_the_average_frame_rate(self):
        lengths = [41, 26, *[20] * 12, 26, 25, *[20] * 12]
        pictures = write_pictures(self.folder / "many", range(len(lengths)))
        film = self.export(pictures, FilmTimes(600, lengths), name="many.mp4")
        self.assertEqual(shown_lengths(film), ticks_of_600(*lengths))

    def test_reads_a_time_base_whose_numerator_is_not_one(self):
        source = self.folder / "source.avi"
        run_ffmpeg("-f", "lavfi", "-i", "testsrc=size=32x32:rate=30000/1001", "-frames:v", 5, source)
        self.assertEqual(read_frame_ticks(source).time_base, Fraction(1001, 30000))
        self.assertEqual(times_of_source(source, [1, 2, 3]), FilmTimes(30000, [1001] * 3))

    def test_stops_at_source_times_that_cannot_be_used(self):
        for times in ([0, None, 40, 60], [0, 20, 20, 40]):
            ticks = FrameTicks(Fraction(1, 600), times, [20] * 4)
            with mock.patch("silent_export.film_times.read_frame_ticks", return_value=ticks):
                self.assert_stops("no usable time for frame", times_of_source, self.source, [0, 1, 2])


class ConstantRateTest(FilmTest):
    def test_frame_rates_are_exact(self):
        pictures = write_pictures(self.folder / "pictures", range(1, 5))
        for number, rate in enumerate(("60", "24000/1001")):
            frame_rate = parse_frame_rate(rate)
            film = self.export(pictures, times_at_frame_rate(frame_rate, 4), name=f"{number}.mp4")
            self.assertEqual(shown_lengths(film), [1 / frame_rate] * 4)

    def test_refuses_a_rounded_frame_rate(self):
        self.assert_stops("such as 30000/1001, not 29.97", parse_frame_rate, "29.97")

    def test_the_film_is_silent_square_pixel_bt709_h264(self):
        pictures = write_pictures(self.folder / "pictures", range(3))
        film = self.export(pictures, times_at_frame_rate(Fraction(30), 3))
        media = probe_media(film)
        video = media["video"]
        self.assertEqual((video["codec"], video["pix"], video["size"]), ("h264", "yuv420p", [WIDTH, HEIGHT]))
        self.assertEqual(set(video["colors"].values()), {"tv", "bt709"})
        self.assertEqual(media["sound_streams"], 0)
        content = film.read_bytes()
        self.assertLess(content.index(b"moov"), content.index(b"mdat"))
        self.assertEqual(video["sar"], "1:1")
        described = call_ffmpeg("-i", film).stderr.decode()
        self.assertEqual(set(re.findall(r"^ +(\w+) +:", described, re.MULTILINE)) - USUAL_TAGS, set())

    def test_keeps_the_colors_of_the_pictures(self):
        pictures = write_pictures(self.folder / "pictures", range(2), flat_colors)
        film = self.export(pictures, times_at_frame_rate(Fraction(30), 2))
        decoded = next(decode_pictures(film, [WIDTH, HEIGHT], [to_rgb(probe_media(film)["video"])]))
        wanted = next(pictures.pictures([0]))
        for column in range(WIDTH // 8, WIDTH, WIDTH // 4):
            difference = decoded[HEIGHT // 2, column].astype(int) - wanted[HEIGHT // 2, column]
            self.assertLessEqual(abs(difference).max(), 3)


class CheckTest(FilmTest):
    def setUp(self):
        super().setUp()
        self.times = times_at_frame_rate(Fraction(30), 8)

    def test_finds_pictures_in_the_wrong_order(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film = self.export(pictures, self.times)
        swap_pictures(pictures, 3, 4)
        result = self.check(film, pictures, self.times)
        self.assertEqual(result.pictures.different_frames, [3, 4])
        self.assertIn("frame 3–4 differs from its picture", result.problems[0])

    def test_finds_a_wrong_order_in_slow_movement(self):
        pictures = write_pictures(self.folder / "pictures", range(8), slowly_moving_picture)
        film = self.export(pictures, self.times)
        swap_pictures(pictures, 5, 6)
        result = self.check(film, pictures, self.times)
        self.assertEqual((result.pictures.different_frames, result.pictures.misplaced_frames), ([], [5, 6]))

    def test_accepts_colored_lettering(self):
        pictures = write_pictures(self.folder / "pictures", range(8), colored_lettering)
        self.export(pictures, self.times)

    def test_finds_another_color_matrix(self):
        pictures = write_pictures(self.folder / "pictures", range(8), colored_lettering)
        with mock.patch("silent_export.h264_encoding.RGB_TO_BT709", TO_BT601):
            result = export_film(self.folder / "film.mp4", pictures, pictures.numbers, self.times, RULE)
        self.assertEqual(result.pictures.different_frames, list(range(8)))

    def test_finds_a_repeated_frame_in_slow_movement(self):
        pictures = write_pictures(self.folder / "pictures", range(8), slowly_moving_picture)
        shown = list(pictures.pictures(pictures.numbers))
        shown[4] = shown[3]
        film = self.folder / "film.mp4"
        encode_film(film, (WIDTH, HEIGHT), shown, self.times)
        self.assertEqual(self.check(film, pictures, self.times).pictures.misplaced_frames, [4])

    def test_finds_a_small_changed_patch(self):
        pictures = write_pictures(self.folder / "pictures", range(8), colored_lettering)
        film = self.export(pictures, self.times)
        changed = colored_lettering(2)
        changed[20:36, 40:56] = (0, 255, 0)
        cv2.imwrite(str(pictures.files[2]), changed)
        self.assertEqual(self.check(film, pictures, self.times).pictures.different_frames, [2])

    def test_stops_at_a_later_picture_of_another_size(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film = self.export(pictures, self.times)
        cv2.imwrite(str(pictures.files[5]), np.zeros((HEIGHT, WIDTH + 2, 3), np.uint8))
        self.assert_stops("picture 5 is 66x96", self.check, film, pictures, self.times)

    def test_finds_stretched_pixels(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film, wide = self.export(pictures, self.times), self.folder / "wide.mp4"
        run_ffmpeg("-i", film, "-c", "copy", "-aspect", "2:1", wide)
        self.assertEqual(self.check(wide, pictures, self.times).problems, ["the pixels are not square: SAR 3:1"])

    def test_compares_a_turned_film_with_the_pictures_it_shows(self):
        for name, stored_picture in (("lying", lying_picture), ("upright", moving_picture)):
            with self.subTest(name):
                stored = write_pictures(self.folder / f"stored_{name}", range(8), stored_picture)
                shown = write_pictures(self.folder / f"shown_{name}", range(8), turned_left(stored_picture))
                turned = self.folder / f"turned_{name}.mp4"
                support.turn_clip(self.export(stored, self.times, name=f"{name}.mp4"), turned, 90)
                self.assertEqual(self.check(turned, shown, self.times).problems, [])
                swap_pictures(shown, 3, 4)
                self.assertEqual(self.check(turned, shown, self.times).pictures.different_frames, [3, 4])

    def test_refuses_a_film_that_shows_another_shape_than_it_stores(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        turned = self.folder / "turned.mp4"
        support.turn_clip(self.export(pictures, self.times), turned, 90)
        result = self.check(turned, pictures, self.times)
        self.assertEqual(result.problems, ["the size is 96x64, the pictures are 64x96"])
        report = "\n".join(report_lines(result))
        self.assertIn("No frame was compared with its picture", report)
        self.assertNotIn("Largest difference", report)

    def test_stops_at_a_film_without_a_video_stream(self):
        """Lets FFmpeg write a file that holds only sound."""
        pictures = write_pictures(self.folder / "pictures", range(8))
        film = self.folder / "sound.mp4"
        run_ffmpeg("-f", "lavfi", "-i", "sine=duration=0.1", film)
        self.assert_stops("finds no picture", self.check, film, pictures, self.times)

    def test_stops_at_a_film_without_frames(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film = support.PROJECT_FOLDER / support.clip_without_frames("no_frames.mp4")
        self.assert_stops("finds no picture", self.check, film, pictures, self.times)

    def test_reports_a_film_that_does_not_decode_cleanly(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film = self.export(pictures, self.times)
        with mock.patch("silent_export.film_check.decode_and_count_frames", return_value=(8, False)):
            self.assertEqual(self.check(film, pictures, self.times).problems, ["the film does not decode cleanly"])

    def test_finds_each_wrong_property_of_the_stream(self):
        right = SQUARE_STREAM | {"colors": BT709}
        self.assertEqual(check_stream({"video": right, "sound_streams": 0}, (WIDTH, HEIGHT)), [])
        wrong = (
            ({"codec": "hevc"}, 0, "the codec is hevc"),
            ({"pix": "yuv444p"}, 0, "the pixel format is yuv444p"),
            ({"colors": BT709 | {"transfer": None}}, 0, "transfer unknown"),
            ({"size": (WIDTH, WIDTH)}, 0, "the size is 64x64, the pictures are 64x96"),
            ({"sar": "2:1"}, 0, "the pixels are not square"),
            ({}, 1, "the film has sound"),
        )
        for change, sound_streams, problem in wrong:
            media = {"video": right | change, "sound_streams": sound_streams}
            self.assertIn(problem, "; ".join(check_stream(media, (WIDTH, HEIGHT))))

    def test_accepts_a_picture_that_does_not_move(self):
        pictures = write_pictures(self.folder / "pictures", range(8), lambda number: moving_picture(0))
        self.export(pictures, self.times)

    def test_finds_sound_and_a_missing_frame(self):
        pictures = write_pictures(self.folder / "pictures", range(8))
        film, loud = self.export(pictures, self.times), self.folder / "loud.mp4"
        tone = ("-f", "lavfi", "-i", "sine=duration=1", "-map", "0:v", "-map", "1:a")
        run_ffmpeg("-i", film, *tone, "-c:v", "copy", "-frames:v", 7, loud)
        problems = self.check(loud, pictures, self.times).problems
        self.assertIn("the film has sound", problems)
        self.assertIn("the film has 7 frames, not 8", problems)

    def test_names_only_the_first_of_many_frames(self):
        self.assertEqual(name_frames([1, 2, 3]), "1–3")
        self.assertEqual(name_frames(range(0, 40, 2)), "0, 2, 4, 6, 8, 10, 12, 14 and more (20 frames)")


class RefusalTest(FilmTest):
    def test_leaves_no_film_when_the_check_fails(self):
        pictures = write_pictures(self.folder / "pictures", range(6))

        def encode_backwards(film, size, frames, times):
            encode_film(film, size, list(frames)[::-1], times)

        with mock.patch("silent_export.film_export.encode_film", encode_backwards):
            times = times_at_frame_rate(Fraction(30), 6)
            result = export_film(self.folder / "film.mp4", pictures, pictures.numbers, times, RULE)
        self.assertTrue(result.problems)
        self.assertEqual([path.name for path in self.folder.iterdir()], ["pictures"])

    def test_does_not_overwrite_a_film_that_appeared_during_the_export(self):
        film, unfinished = self.folder / "film.mp4", self.folder / "unfinished.mp4"
        film.write_text("theirs")
        unfinished.write_text("ours")
        self.assert_stops("is not overwritten", keep_film, unfinished, film)
        self.assertEqual(film.read_text(), "theirs")

    def test_gives_a_reason_when_the_encoder_is_killed(self):
        killed = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
        with mock.patch("silent_export.h264_encoding.encoder_command", return_value=killed):
            times = times_at_frame_rate(Fraction(30), 1)
            self.assert_stops("ended by signal 9", encode_film, self.folder / "film.mp4", (2, 2), [], times)

    def test_stops_at_a_picture_of_another_size(self):
        pictures = write_pictures(self.folder / "pictures", range(4))
        cv2.imwrite(str(pictures.files[2]), np.zeros((HEIGHT, WIDTH + 2, 3), np.uint8))
        times = times_at_frame_rate(Fraction(30), 4)
        self.assert_stops(
            "picture 2 is 66x96", export_film, self.folder / "film.mp4", pictures, [0, 1, 2, 3], times, RULE
        )
        self.assertEqual([path.name for path in self.folder.iterdir()], ["pictures"])

    def test_stops_at_odd_sides(self):
        pictures = write_pictures(self.folder / "pictures", range(2), lambda number: np.zeros((9, 8, 3), np.uint8))
        times = times_at_frame_rate(Fraction(30), 2)
        self.assert_stops("must be even", export_film, self.folder / "film.mp4", pictures, [0, 1], times, RULE)

    def test_stops_at_a_gap_in_the_picture_numbers(self):
        pictures = write_pictures(self.folder / "pictures", (0, 1, 4))
        self.assert_stops("has no frame 2–3", film_frame_numbers, pictures, None)
        self.assertEqual(film_frame_numbers(pictures, range(0, 2)), [0, 1])


class ExportToolTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        write_pictures(self.folder / "pictures", range(4))

    def export(self, *options):
        arguments = (self.folder / "pictures", self.folder / "out/film.mp4", "--fps", "30", *options)
        return support.run_tool("export_silent_film.py", *arguments)

    def test_writes_the_film_and_a_report_and_never_overwrites(self):
        support.run_successfully(self.export())
        film = self.folder / "out/film.mp4"
        review = self.folder / "review/EXPORT_film"
        self.assertIn("correct in all 4 frames", (review / "report.md").read_text())
        self.assertEqual(json.loads((review / "export.json").read_text())["problems"], [])
        content = film.read_bytes()
        again = self.export()
        self.assertIn("already exists", again.text)
        self.assertEqual(film.read_bytes(), content)
        support.run_successfully(self.export("--check"))
        self.assertTrue((self.folder / "review/EXPORT_film_02/report.md").is_file())

    def test_a_failed_check_ends_with_an_error_that_names_the_frames(self):
        support.run_successfully(self.export())
        swap_pictures(PictureFolder(self.folder / "pictures"), 1, 2)
        result = self.export("--check")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("frame 1–2 differs from its picture", result.text)
