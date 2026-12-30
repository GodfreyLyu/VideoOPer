import numpy as np

import support

from film_join.mouth_on_screen import neighbouring_frames, opening_at, pictures_description


class OpeningBetweenFramesTest(support.unittest.TestCase):
    def test_names_the_frames_on_both_sides(self):
        self.assertEqual(neighbouring_frames(4.25), (4, 5))
        self.assertEqual(neighbouring_frames(7.0), (7, 7))

    def test_interpolates_between_two_clip_frames(self):
        openings = {(0, 4): 0.1, (0, 5): 0.3}
        self.assertAlmostEqual(opening_at(openings, 0, 4.25), 0.15)

    def test_uses_the_frame_itself_on_a_whole_position(self):
        self.assertAlmostEqual(opening_at({(1, 7): 0.2}, 1, 7.0), 0.2)

    def test_is_missing_when_a_neighbour_has_no_mouth(self):
        self.assertTrue(np.isnan(opening_at({(0, 4): 0.1}, 0, 4.5)))

    def test_keeps_the_parts_apart(self):
        self.assertTrue(np.isnan(opening_at({(1, 4): 0.1, (1, 5): 0.3}, 0, 4.5)))


class PicturesDescriptionTest(support.unittest.TestCase):
    def part(self, **settings):
        return type("Part", (), {"sha256": "abc", "settings": settings})()

    def test_changes_with_the_frames_and_the_adjustments(self):
        plain = pictures_description(self.part(), [3, 4])
        self.assertEqual(plain, pictures_description(self.part(), [4, 3, 4]))
        self.assertNotEqual(plain, pictures_description(self.part(), [3, 5]))
        self.assertNotEqual(plain, pictures_description(self.part(move=[4, 0]), [3, 4]))
