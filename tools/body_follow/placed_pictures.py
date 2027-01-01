import cv2
import numpy as np

from body_follow.body_parts import Box

MEASURING_WIDTH = 720
PICTURES_AT_ONCE = 32


def read_one(pictures, number):
    return next(pictures.pictures([number]))


def picture_size(pictures, number):
    height, width = read_one(pictures, number).shape[:2]
    return width, height


class PlacedPictures:
    def __init__(self, pictures, size, place, film_width):
        self.pictures = pictures
        self.corner = np.array([place.left, place.top], float)
        self.pixel_size = film_width / MEASURING_WIDTH
        height = place.height_for(size)
        self.area = Box(place.left, place.top, place.left + place.width, place.top + height)
        self.measuring_size = (round(place.width / self.pixel_size), round(height / self.pixel_size))

    def picture(self, number):
        return read_one(self.pictures, number)

    def prepare(self, picture):
        gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
        is_smaller = self.measuring_size[0] < gray.shape[1]
        return cv2.resize(gray, self.measuring_size, interpolation=cv2.INTER_AREA if is_smaller else cv2.INTER_LINEAR)

    def forwards(self, numbers):
        if numbers:
            yield from map(self.prepare, self.pictures.pictures(numbers))

    def backwards(self, numbers):
        for end in range(len(numbers), 0, -PICTURES_AT_ONCE):
            yield from reversed(list(self.forwards(numbers[max(0, end - PICTURES_AT_ONCE) : end])))

    def box_to_measure(self, box):
        left_top, right_bottom = np.array(box[:2]), np.array(box[2:])
        return [*(left_top - self.corner) / self.pixel_size, *(right_bottom - self.corner) / self.pixel_size]

    def motion_in_film(self, motion):
        turn, shift = motion[:, :2], motion[:, 2]
        return np.column_stack([turn, shift * self.pixel_size + self.corner - turn @ self.corner])

    def motion_to_measure(self, motion):
        turn, shift = motion[:, :2], motion[:, 2]
        return np.column_stack([turn, (shift - self.corner + turn @ self.corner) / self.pixel_size])
