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
        from vision.apple_vision import describe_frames, describe_images

        picture = random_pattern()
        Image.fromarray(picture).save(self.folder / "pattern.png")
        from_file = describe_images("image-features", [self.folder / "pattern.png"])
        self.assertIn("features", from_file[0])
        self.assertEqual(describe_frames("image-features", picture[None]), from_file)

    def test_keeps_the_people_it_found(self):
        from vision import apple_vision

        frames = np.zeros((2, 64, 36, 3), np.uint8)
        with mock.patch.object(apple_vision, "PEOPLE_CACHE", self.folder / "cache"):
            found = apple_vision.locate_people_in_frames(frames)
            with mock.patch.object(apple_vision, "describe_frames") as describe:
                self.assertEqual(apple_vision.locate_people_in_frames(frames), found)
            describe.assert_not_called()
        self.assertEqual(len(found), 2)
