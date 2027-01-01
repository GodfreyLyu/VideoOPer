import os
import subprocess
from unittest import mock

import cv2
import numpy as np
from PIL import Image

import support


def random_pattern():
    blocks = np.random.default_rng(1).integers(0, 255, (16, 9, 3), dtype=np.uint8)
    return cv2.resize(blocks, (360, 640), interpolation=cv2.INTER_CUBIC)


@support.needs_apple_vision
class RawFramesTest(support.TemporaryFolderTest):
    def test_reads_raw_frames_from_a_pipe(self):
        from vision.apple_vision import describe_images
        from vision.vision_pipe import describe_frames

        picture = random_pattern()
        Image.fromarray(picture).save(self.folder / "pattern.png")
        from_file = describe_images("image-features", [self.folder / "pattern.png"])
        self.assertIn("features", from_file[0])
        self.assertEqual(describe_frames("image-features", picture[None]), from_file)

    def locate_people(self, frames, description):
        from vision.people_locator import PeopleLocator

        with PeopleLocator((frames.shape[2], frames.shape[1]), description) as locator:
            for frame in frames:
                locator.send(frame)
            return locator.people()

    def test_keeps_the_people_it_found(self):
        from vision import people_locator

        frames = np.zeros((2, 64, 36, 3), np.uint8)
        self.assertEqual(people_locator.PEOPLE_CACHE, support.SCRATCH / "people_cache")
        found = self.locate_people(frames, "two black frames")
        with mock.patch.object(people_locator, "VisionPipe") as pipe:
            self.assertEqual(self.locate_people(frames, "two black frames"), found)
        pipe.assert_not_called()
        self.assertEqual(len(found), 2)

    def test_keys_the_cache_by_description_and_system(self):
        from vision import people_locator

        first = people_locator.cache_file("clip one")
        self.assertNotEqual(people_locator.cache_file("clip two"), first)
        with mock.patch("platform.mac_ver", return_value=("99.0", ("", "", ""), "")):
            self.assertNotEqual(people_locator.cache_file("clip one"), first)
        with mock.patch.object(people_locator, "ffmpeg_version", return_value="ffmpeg version 99.0"):
            self.assertNotEqual(people_locator.cache_file("clip one"), first)


class VisionProgramTest(support.TemporaryFolderTest, support.StopTest):
    def setUp(self):
        from vision import apple_vision

        super().setUp()
        self.vision = apple_vision
        self.source = self.folder / "greeting.swift"
        self.build_folder = self.folder / "build"
        replaced = mock.patch.object(apple_vision, "BUILD_FOLDER", self.build_folder)
        replaced.start()
        self.addCleanup(replaced.stop)
        self.addCleanup(apple_vision.vision_program.cache_clear)

    def test_says_what_is_needed_without_apple_vision(self):
        with mock.patch.object(self.vision, "vision_is_available", return_value=False):
            self.assert_stops("needs macOS", self.vision.vision_program, self.source)

    def test_compiles_each_program_once_and_again_after_a_change(self):
        compiled = []

        def compile_program(source, program):
            compiled.append(program.name)
            program.parent.mkdir(exist_ok=True)
            program.touch()

        other = self.folder / "farewell.swift"
        self.source.touch()
        other.touch()
        with (
            mock.patch.object(self.vision, "compile_program", compile_program),
            mock.patch.object(self.vision, "vision_is_available", return_value=True),
        ):
            for source in (self.source, self.source, other):
                self.vision.vision_program.cache_clear()
                self.vision.vision_program(source)
            self.assertEqual(compiled, ["greeting", "farewell"])
            os.utime(self.source, (2**31, 2**31))
            self.vision.vision_program.cache_clear()
            self.vision.vision_program(self.source)
        self.assertEqual(compiled, ["greeting", "farewell", "greeting"])

    @support.needs_apple_vision
    def test_runs_what_it_compiled_and_names_a_broken_source(self):
        self.source.write_text('print("good morning")', encoding="utf-8")
        program = self.vision.vision_program(self.source)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "good morning\n")
        broken = self.folder / "broken.swift"
        broken.write_text("let", encoding="utf-8")
        self.assert_stops("broken.swift did not compile", self.vision.vision_program, broken)
