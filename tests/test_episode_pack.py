import csv
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

import support

from episode_pack import shared_records
from episode_pack.delivery import Delivery, Picture, Source
from episode_pack.delivery_folder import COMPARISON, DeliveryFolder
from episode_pack.dialogue_tracks import Dialogue, load_dialogue
from episode_pack.exports import write_subtitles, write_timeline
from episode_pack.handoff_update import place_packing_record
from episode_pack.comparison_video import export_comparison
from episode_pack.input_checks import check_picture_colors, count_opening_frames, load_picture, load_source
from episode_pack.manifest_update import replace_file_records, update_key_files, update_totals
from episode_pack.pack_config import file_in_project, read_pack_config
from episode_pack.project_files import collect_project_files
from episode_pack.project_zip import find_tool_files
from episode_pack.subtitles import Cue, read_subtitles, subtitle_file_text, timecode
from episode_pack.verification import compare_sound_with_dialogue
from episode_pack.video_exports import export_silent_film
from shared.ffmpeg import probe_media, run_ffmpeg
from shared.sound import SAMPLE_RATE, write_stereo_wav
from shared.video_colors import to_rgb
from shared.video_decoding import decode_pictures

FILM_SECONDS = 2
START, END = "<!-- pack EP01 start -->", "<!-- pack EP01 end -->"
UNTAGGED = {"range": None, "matrix": None, "primaries": None, "transfer": None}
UNTAGGED_VIDEO = {"pix": "yuv420p", "colors": UNTAGGED}
RUST = [192, 48, 32]
UNTAGGED_BT709 = (
    "format=rgb24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=range=unknown:colorspace=unknown:color_primaries=unknown:color_trc=unknown"
)


def tone_track(start, end, seconds=FILM_SECONDS, volume=8000):
    samples = np.zeros(round(seconds * SAMPLE_RATE))
    first, last = round(start * SAMPLE_RATE), round(end * SAMPLE_RATE)
    samples[first:last] = volume * np.sin(np.arange(last - first) / 20)
    return np.repeat(np.round(samples).astype(int)[:, None], 2, 1)


def write_track(name, samples):
    path = support.PROJECT_FOLDER / name
    path.unlink(missing_ok=True)
    write_stereo_wav(path, samples)
    return name


def write_pack_config(**changes):
    config = {
        "episode": "EP01",
        "phase": "Phase6",
        "picture": support.small_clip("picture.mp4", seconds=FILM_SECONDS, size="720x1280"),
        "lines": [
            {"name": "Line1", "text": "First line", "file": write_track("first.wav", tone_track(0.2, 0.6))},
            {"name": "Line2", "text": "Second line", "file": write_track("second.wav", tone_track(1.0, 1.5))},
        ],
    }
    file = support.PROJECT_FOLDER / "pack.json"
    file.write_text(json.dumps(config | changes), encoding="utf-8")
    return file


def pack_config(**changes):
    return read_pack_config(write_pack_config(**changes))


def film_picture():
    return Picture(Path("picture.mp4"), 24.0, FILM_SECONDS * 24, False, UNTAGGED_VIDEO)


class SubtitlesTest(support.TemporaryFolderTest, support.StopTest):
    def test_writes_timecodes(self):
        self.assertEqual(timecode(3723.4567), "01:02:03,457")
        self.assertEqual(timecode(59.9996), "00:01:00,000")

    def test_reads_what_it_writes(self):
        cues = [Cue(0.3, 1.7, "First line"), Cue(5.0, 6.6, "Second line\nin two rows")]
        file = self.folder / "lines.srt"
        file.write_text(subtitle_file_text(cues), encoding="utf-8")
        self.assertEqual(read_subtitles(file), cues)

    def test_reads_files_from_windows(self):
        file = self.folder / "lines.srt"
        file.write_bytes("\ufeff1\r\n00:00:01.500 --> 00:00:02.000\r\nLine\r\n".encode())
        self.assertEqual(read_subtitles(file), [Cue(1.5, 2.0, "Line")])

    def test_stops_on_a_wrong_format(self):
        file = self.folder / "lines.srt"
        file.write_text("1\nno time\n", encoding="utf-8")
        self.assert_stops("wrong subtitle format", read_subtitles, file)


class PackConfigTest(support.StopTest):
    def test_explains_every_mistake(self):
        mistakes = [
            ({"x": 1}, "unknown item in the config: x"),
            ({"phase": ""}, "the config has no phase"),
            ({"phase": "a b"}, "phase may only contain"),
            ({"episode": "1"}, "episode must match"),
            ({"lines": []}, "at least one of lines and dialogue is needed"),
            ({"lines": [], "dialogue": "mix.wav"}, "subtitles is needed"),
        ]
        for changes, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, pack_config, **changes)
        self.assert_stops("cannot read the config", read_pack_config, "missing.json")

    def test_uses_defaults_for_empty_items(self):
        config = pack_config(subtitles=None, opening_s=None, source_from_s=None)
        self.assertEqual((config.subtitles, config.opening_s, config.source_from_s), (None, 0, 0))

    def test_files_must_be_inside_the_project(self):
        self.assert_stops("not inside the project folder", file_in_project, "../outside.mp4")


class DialogueTest(support.StopTest):
    def load(self, **changes):
        return load_dialogue(pack_config(**changes), film_picture())

    def write_subtitles(self, *cues):
        path = support.PROJECT_FOLDER / "lines.srt"
        path.write_text(subtitle_file_text([Cue(*cue) for cue in cues]), encoding="utf-8")
        return {"subtitles": path.name}

    def line(self, name, samples):
        return {"name": name, "text": name, "file": write_track(f"{name}.wav", samples)}

    def test_finds_the_time_of_every_line(self):
        cues = self.load().cues
        self.assertEqual([cue.text for cue in cues], ["First line", "Second line"])
        self.assertAlmostEqual(cues[0].start, 0.2, delta=0.01)
        self.assertAlmostEqual(cues[1].end, 1.5, delta=0.01)

    def test_accepts_a_mix_that_equals_the_lines(self):
        mix = tone_track(0.2, 0.6) + tone_track(1.0, 1.5)
        self.assertTrue((self.load(dialogue=write_track("mix.wav", mix)).mix == mix).all())

    def test_prefers_the_given_subtitles(self):
        subtitles = self.write_subtitles((0.1, 0.7, "First line"), (0.9, 1.6, "Second line"))
        self.assertEqual(self.load(**subtitles).cues[0], Cue(0.1, 0.7, "First line"))

    def test_explains_wrong_sound(self):
        mistakes = [
            ({"dialogue": write_track("other.wav", tone_track(0.2, 0.6))}, "does not equal the sum"),
            ({"lines": [self.line("Short", tone_track(0.1, 0.5, seconds=1))]}, "must be the same length"),
            ({"lines": [self.line("Silent", tone_track(0, 0))]}, "Silent is silent"),
            ({"lines": [self.line(name, tone_track(0, 1, volume=20000)) for name in "AB"]}, "clips when"),
            ({"lines": [self.line("Late", tone_track(1, 1.5)), self.line("Early", tone_track(0, 0.5))]}, "time order"),
        ]
        for changes, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, self.load, **changes)

    def test_explains_wrong_subtitles(self):
        mistakes = [
            ([(0.1, 0.7, "Other"), (0.9, 1.6, "Second line")], "differs from lines"),
            ([(0.1, 0.7, "First line"), (0.9, 5.0, "Second line")], "runs outside the film"),
            ([(0.65, 0.9, "First line"), (0.95, 1.6, "Second line")], "no sound during the subtitle"),
        ]
        for cues, message in mistakes:
            with self.subTest(message):
                self.assert_stops(message, self.load, **self.write_subtitles(*cues))

    def test_refuses_other_sound_formats(self):
        (support.PROJECT_FOLDER / "text.wav").write_text("not a sound", encoding="utf-8")
        line = {"name": "Line", "text": "Line", "file": "text.wav"}
        self.assert_stops("not a usable WAV", self.load, lines=[line])


class PictureTest(support.StopTest):
    def test_reads_the_approved_picture(self):
        picture = load_picture(pack_config())
        self.assertEqual((picture.frame_count, picture.frame_rate, picture.has_sound), (48, 24, False))

    def test_refuses_another_size(self):
        self.assert_stops("must be 720x1280 H.264", load_picture, pack_config(picture=support.small_clip()))

    def assert_refuses_flag(self, stored_size, *flag):
        """Lets FFmpeg copy a clip with a flag that turns or mirrors the picture."""
        clip = support.PROJECT_FOLDER / support.small_clip(f"stored_{stored_size}.mp4", size=stored_size)
        run_ffmpeg(*flag, "-i", clip, "-c", "copy", "-y", clip.with_name("flagged.mp4"))
        self.assert_stops("flagged.mp4 has a rotation flag", load_picture, pack_config(picture="flagged.mp4"))

    def test_refuses_a_flag_that_turns_or_mirrors_the_picture(self):
        for flag in (("-display_rotation", 90), ("-display_rotation", 180), ("-display_hflip",), ("-display_vflip",)):
            with self.subTest(flag):
                self.assert_refuses_flag("720x1280", *flag)
        self.assert_refuses_flag("1280x720", "-display_rotation", 90)

    def test_refuses_a_flag_inside_the_h264_stream(self):
        """Lets FFmpeg write the flag into the encoded picture instead of the file."""
        clip = support.PROJECT_FOLDER / support.small_clip("plain.mp4", size="720x1280")
        flag = ("-bsf:v", "h264_metadata=display_orientation=insert:rotate=180")
        run_ffmpeg("-i", clip, "-c", "copy", *flag, "-y", clip.with_name("flag_in_stream.mp4"))
        self.assert_stops("has a rotation flag", load_picture, pack_config(picture="flag_in_stream.mp4"))

    def test_refuses_a_film_without_a_picture(self):
        for name in (
            support.clip_without_frames("no_frames.mp4", size="720x1280"),
            write_track("sound.wav", tone_track(0, 1)),
        ):
            with self.subTest(name):
                self.assert_stops(f"{name} has no picture", load_picture, pack_config(picture=name))

    def test_needs_bt709_colors(self):
        for matrix, color_range in (("bt709", "tv"), (None, None), ("bt709", None)):
            check_picture_colors(UNTAGGED | {"matrix": matrix, "range": color_range})
        bt601 = UNTAGGED | {"matrix": "bt470bg", "range": "tv"}
        self.assert_stops("BT.709 colors with limited range, not bt470bg", check_picture_colors, bt601)
        self.assert_stops(
            "not bt709 with pc range", check_picture_colors, UNTAGGED | {"matrix": "bt709", "range": "pc"}
        )

    def test_checks_the_length_of_the_opening(self):
        self.assertEqual(count_opening_frames(pack_config(opening_s=0.5), film_picture()), 12)
        self.assert_stops("longer than the film", count_opening_frames, pack_config(opening_s=2), film_picture())

    def test_measures_how_much_source_is_missing(self):
        config = pack_config(source=support.small_clip(), source_from_s=1)
        self.assertAlmostEqual(load_source(config, film_picture(), 0).missing_seconds, 1, delta=0.05)


class ExportTest(support.TemporaryFolderTest, support.StopTest):
    def delivery(self, picture=None, **changes):
        config, picture = pack_config(**changes), picture or film_picture()
        folder = DeliveryFolder(self.folder, config.episode, config.phase)
        folder.create()
        return Delivery(config, folder, picture, 12, load_dialogue(config, picture), None, [])

    def rust_clip(self, name):
        path = self.folder / name
        run_ffmpeg("-f", "lavfi", "-i", "color=c=0xC03020:s=90x160:r=24:d=2", "-vf", UNTAGGED_BT709, path)
        return path

    def test_shows_untagged_clips_in_bt709_colors_side_by_side(self):
        picture_path, source_path = self.rust_clip("film.mp4"), self.rust_clip("source.mp4")
        delivery = self.delivery(Picture(picture_path, 24.0, 48, False, probe_media(picture_path)["video"]))
        delivery.source = Source(source_path, 0, 0, probe_media(source_path)["video"])
        export_comparison(delivery)
        comparison = delivery.folder.video(COMPARISON)
        filters = ["select=eq(n\\,30)", to_rgb(probe_media(comparison)["video"])]
        picture = list(decode_pictures(comparison, (1080, 1030), filters))[0]
        for left in (270, 810):
            self.assertLessEqual(abs(picture[550, left].astype(int) - RUST).max(), 4, left)

    def test_makes_subtitles_from_the_lines(self):
        delivery = self.delivery()
        write_subtitles(delivery)
        written = read_subtitles(delivery.folder.subtitles)
        self.assertEqual([cue.text for cue in written], ["First line", "Second line"])
        self.assertAlmostEqual(written[1].start, 1.0, delta=0.01)

    def test_copies_given_subtitles_unchanged(self):
        text = "1\n00:00:00,100 --> 00:00:00,700\nFirst line\n\n2\n00:00:00,900 --> 00:00:01,600\nSecond line"
        (support.PROJECT_FOLDER / "given.srt").write_text(text, encoding="utf-8")
        delivery = self.delivery(subtitles="given.srt")
        write_subtitles(delivery)
        self.assertEqual(delivery.folder.subtitles.read_text(encoding="utf-8"), text)

    def test_keeps_earlier_subtitles_only_when_they_agree(self):
        delivery = self.delivery()
        write_subtitles(delivery)
        write_subtitles(delivery)
        delivery.dialogue = Dialogue([], delivery.dialogue.mix, [Cue(0, 1, "Another line")])
        self.assert_stops("already exists and differs", write_subtitles, delivery)

    def test_makes_a_timeline_from_opening_main_part_and_lines(self):
        delivery = self.delivery(source=support.small_clip(), source_from_s=3)
        write_timeline(delivery)
        with open(delivery.folder.timeline, encoding="utf-8-sig") as file:
            rows = [(row["name"], row["film_in_s"], row["film_out_s"], row["note"]) for row in csv.DictReader(file)]
        self.assertEqual(rows[:2], [("Opening", "0", "0.5", ""), ("Main part", "0.5", "2.0", "source from 3 s")])
        self.assertEqual([row[0] for row in rows[2:]], ["Line1", "Line2"])

    def test_removes_the_sound_of_the_picture(self):
        path = support.PROJECT_FOLDER / support.small_clip("sound.mp4", sound=True)
        delivery = self.delivery(Picture(path, 24.0, 48, True, UNTAGGED_VIDEO))
        export_silent_film(delivery)
        self.assertEqual(probe_media(delivery.folder.video("Clean"))["sound_streams"], 0)


class ProjectFilesTest(support.StopTest):
    def setUp(self):
        self.source = support.PROJECT_FOLDER / "EP01/source/original.mov"
        self.copy = support.PROJECT_FOLDER / "EP01/work/renamed.mp4"
        for path in (self.source, self.copy):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"source footage")
        for name in ("notes.md", "EP01_Compare.mp4"):
            (self.copy.parent / name).write_text(name, encoding="utf-8")

    def collect(self, *patterns):
        config = pack_config(project_files=list(patterns))
        picture = Picture(support.PROJECT_FOLDER / config.picture, 24.0, 48, False, UNTAGGED_VIDEO)
        return collect_project_files(config, picture, Source(self.source, 0, 0, UNTAGGED_VIDEO))

    def test_collects_every_file_once(self):
        names = [path.name for path in self.collect("EP01/work/*.md", "EP01/work/notes.md")]
        self.assertEqual(names, ["picture.mp4", "first.wav", "second.wav", "notes.md"])

    def test_refuses_source_footage_and_comparisons(self):
        for pattern in ("EP01/source/*", "EP01/work/renamed.mp4", "EP01/work/EP01_Compare.mp4"):
            with self.subTest(pattern):
                self.assert_stops("may not go into the project zip", self.collect, pattern)

    def test_explains_wrong_patterns(self):
        self.assert_stops("nothing matches", self.collect, "EP01/missing/*")
        self.assert_stops("must be a relative path", self.collect, "../*")


class SoundAlignmentTest(support.unittest.TestCase):
    def setUp(self):
        self.dialogue = np.random.default_rng(3).normal(0, 0.1, SAMPLE_RATE)

    def test_accepts_aligned_sound(self):
        results, problems = compare_sound_with_dialogue("Film", self.dialogue, self.dialogue)
        self.assertEqual((results["Film_audio_offset_ms"], problems), (0, []))

    def test_finds_shifted_sound(self):
        results, problems = compare_sound_with_dialogue("Film", np.roll(self.dialogue, 960), self.dialogue)
        self.assertEqual(results["Film_audio_offset_ms"], 20)
        self.assertEqual(problems, ["the sound of Film is not aligned with the dialogue"])

    def test_skips_parts_without_dialogue(self):
        results, problems = compare_sound_with_dialogue("Opening", self.dialogue, self.dialogue * 0)
        self.assertEqual((results, problems), ({"Opening_audio": "no dialogue in this part"}, []))


class HandoffTest(support.StopTest):
    record = f"{START}\nnew\n{END}"

    def place(self, text):
        return place_packing_record(text, "EP01", self.record)

    def test_goes_before_the_first_section(self):
        self.assertEqual(self.place("# Title\n\n## Next\ntext\n"), f"# Title\n\n{self.record}\n\n## Next\ntext\n")

    def test_goes_to_the_end_without_sections(self):
        self.assertEqual(self.place("# Title\n"), f"# Title\n\n{self.record}\n")

    def test_replaces_only_the_old_record(self):
        old = f"before\n{START}\nold\n{END}\nafter"
        self.assertEqual(self.place(old), f"before\n{self.record}\nafter")

    def test_stops_when_a_marker_is_missing(self):
        self.assert_stops("markers in the handoff record are incomplete", self.place, f"{START}\nold")


class ManifestTest(support.TemporaryFolderTest):
    def test_replaces_the_records_of_delivered_files(self):
        folder = DeliveryFolder(self.folder, "EP01", "Phase6")
        folder.create()
        folder.video("Clean").write_bytes(b"12345")
        (folder.path / ".DS_Store").touch()
        other = {"path": "other.txt", "bytes": 2, "sha256": "a"}
        old = {"path": "EP01/Phase6/outputs/EP01_Phase6_Clean.mp4", "bytes": 1, "sha256": "b"}
        manifest = {"files": [old, other]}
        replace_file_records(manifest, folder)
        update_totals(manifest)
        self.assertEqual([record["bytes"] for record in manifest["files"]], [2, 5])
        self.assertEqual(manifest["files"][1]["role"], "delivery")
        self.assertEqual((manifest["source_file_count"], manifest["source_bytes"]), (2, 7))

    def test_remembers_replaced_key_files(self):
        manifest = {"key_files": {"EP01_dialogue": "old.wav", "EP01_opening": "same.mp4"}}
        replaced = update_key_files(manifest, {"EP01_dialogue": "new.wav", "EP01_opening": "same.mp4"})
        self.assertEqual(replaced, {"EP01_dialogue": "old.wav"})
        self.assertEqual(manifest["key_files"]["EP01_dialogue"], "new.wav")


class SharedRecordsTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        super().setUp()
        self.files = [self.folder / name for name in (shared_records.MANIFEST, shared_records.HANDOFF)]
        for file in self.files:
            file.write_text("old", encoding="utf-8")

    def test_waits_after_a_recent_change(self):
        check = shared_records.check_nobody_is_writing
        self.assert_stops("another task may be writing", check, self.folder, False)
        check(self.folder, True)
        for file in self.files:
            os.utime(file, (time.time() - 999,) * 2)
        check(self.folder, False)

    def test_allows_one_writer_at_a_time(self):
        with shared_records.records_lock(self.folder):
            self.assert_stops("another run is writing", shared_records.records_lock(self.folder).__enter__)
        with shared_records.records_lock(self.folder):
            pass

    def test_writes_nothing_after_a_late_change(self):
        contents = {file: file.read_bytes() for file in self.files}
        self.files[1].write_text("changed by someone", encoding="utf-8")
        new_texts = dict.fromkeys(self.files, "new")
        self.assert_stops("nothing was written", shared_records.replace_records, contents, new_texts)
        self.assertEqual([file.read_text() for file in self.files], ["old", "changed by someone"])
        self.assertEqual(sorted(self.folder.iterdir()), sorted(self.files))

    def test_replaces_all_records(self):
        contents = {file: file.read_bytes() for file in self.files}
        shared_records.replace_records(contents, dict.fromkeys(self.files, "new"))
        self.assertEqual([file.read_text() for file in self.files], ["new", "new"])


class ProjectZipTest(support.unittest.TestCase):
    def test_holds_every_package_that_the_tools_import(self):
        packages = {name.split("/")[2] for name in find_tool_files() if name.count("/") == 3}
        self.assertEqual(packages, {"shared", "episode_pack", "film_join", "color_match", "vision"})
        self.assertIn("videooper/tools/vision/apple_vision.swift", find_tool_files())
        for path in find_tool_files().values():
            self.assertNotIn("from face_check", path.read_text(encoding="utf-8"), path)
            self.assertNotIn("from clip_check", path.read_text(encoding="utf-8"), path)


class DemoTest(support.TemporaryFolderTest):
    @classmethod
    def setUpClass(cls):
        cls.project = support.joined_demo()
        cls.config = cls.project / "EP01/Phase5/film_v01/pack.json"
        cls.records = {name: (cls.project / name).read_bytes() for name in ("manifest.json", "Handoff.md")}
        cls.packed = support.SCRATCH / "packed"
        support.run_successfully(cls.pack(cls.config, "--test", cls.packed, "--no-register"))
        cls.delivery = cls.packed / "EP01/Phase5"

    @staticmethod
    def pack(*arguments):
        return support.run_tool("pack_episode.py", *arguments)

    def read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def copy_delivery(self):
        return shutil.copytree(self.packed, self.folder / "packed")

    def register(self, packed, *arguments):
        return self.pack(self.config, "--test", packed, "--register-only", "--by", "tester", *arguments)

    def test_delivers_verified_files(self):
        result = self.read_json(self.delivery / "logs/verification.json")
        self.assertEqual(set(result["files"]), {"Clean", "720p", "Opening_Clean", "Opening", "Compare"})
        self.assertEqual(result["files"]["Opening"]["frames"], 60)
        for check in ("picture_same_as_approved", "sound_and_silent_same_frames", "lines_sum_to_mix"):
            self.assertTrue(result[check], check)
        self.assertIn("4 videos identical byte for byte", result["project_zip"]["rebuild"])
        with open(self.delivery / "edit/Timeline.csv", encoding="utf-8-sig") as file:
            self.assertEqual(len(list(csv.reader(file))), 6)

    def test_keeps_source_footage_out_of_the_zip(self):
        with zipfile.ZipFile(self.delivery / "outputs/EP01_Phase5_Project.zip") as archive:
            names = archive.namelist()
        self.assertIn("videooper.json", names)
        self.assertIn("videooper/tools/film_join/film.py", names)
        self.assertEqual([name for name in names if "original" in name or "Compare" in name], [])

    def test_no_register_leaves_the_records_alone(self):
        for name, content in self.records.items():
            self.assertEqual((self.project / name).read_bytes(), content)
            self.assertEqual((self.packed / name).read_bytes(), content)

    def test_registers_later_and_only_once(self):
        packed = self.copy_delivery()
        support.run_successfully(self.register(packed))
        time.sleep(1)
        support.run_successfully(self.register(packed, "--force"))
        manifest = self.read_json(packed / "manifest.json")
        self.assertEqual(manifest["key_files"]["EP01_latest_master"], "EP01/Phase5/outputs/EP01_Phase5_720p.mp4")
        self.assertEqual(manifest["checks"]["EP01_Phase5"]["packaged_by"], "tester")
        self.assertEqual(manifest["episode_status"]["EP01"].count("is packed and verified"), 1)
        handoff = (packed / "Handoff.md").read_text(encoding="utf-8")
        self.assertEqual((handoff.count(START), handoff.count("packing record")), (1, 1))
        archived = {path.read_bytes() for path in (packed / "archive").iterdir()}
        self.assertLessEqual(set(self.records.values()), archived)

    def test_refuses_files_that_changed_after_the_check(self):
        packed = self.copy_delivery()
        with open(packed / "EP01/Phase5/audio/EP01_Phase5_Dialogue.wav", "ab") as file:
            file.write(b"x")
        self.assertIn("changed since it was verified", self.register(packed).text)

    def test_never_overwrites_a_delivery(self):
        delivered = self.project / "EP01/Phase7/outputs/EP01_Phase7_Clean.mp4"
        delivered.parent.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.project / "EP01/Phase7")
        delivered.touch()
        config = self.config.with_name("phase7.json")
        config.write_text(json.dumps(self.read_json(self.config) | {"phase": "Phase7"}), encoding="utf-8")
        result = self.pack(config, "--check")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("will not be overwritten", result.text)

    def test_needs_a_person_in_charge(self):
        self.assertIn("say who is in charge", self.pack(self.config).text)

    def test_needs_an_empty_test_folder(self):
        result = self.pack(self.config, "--test", self.project, "--no-register")
        self.assertIn("is not an empty folder", result.text)
