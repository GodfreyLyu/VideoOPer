from collections import deque
from itertools import pairwise

from outline_check.mask_reading import read_mask
from shared.errors import Stop
from shared.frame_numbers import require_numbers
from shared.numbered_pictures import find_numbered_pictures
from shared.picture_size import describe_size, picture_size

NEIGHBORS = 2
LEAST_FRAMES = 3


def split_at_gaps(numbers):
    runs = [[numbers[0]]]
    for previous, number in pairwise(numbers):
        if number == previous + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return runs


class MaskFolder:
    def __init__(self, path, wanted):
        self.path = path
        self.files = find_numbered_pictures(path)
        self.numbers = list(wanted or self.files)
        require_numbers(path, self.files, self.numbers)
        self.runs = split_at_gaps(self.numbers)
        if max(map(len, self.runs)) < LEAST_FRAMES:
            raise Stop(f"at least {LEAST_FRAMES} masks with frame numbers in a row are needed")
        self.size = picture_size(read_mask(self.files[self.numbers[0]]))

    @property
    def unjudged_numbers(self):
        return sorted({number for run in self.runs for number in (run[0], run[-1])})

    @property
    def missing_numbers(self):
        return sorted(set(range(self.numbers[0], self.numbers[-1])) - set(self.numbers))

    def read(self, number):
        mask = read_mask(self.files[number])
        if picture_size(mask) != self.size:
            sizes = [describe_size(size) for size in (picture_size(mask), self.size)]
            raise Stop(f"the mask of frame {number} is {sizes[0]}, the first one is {sizes[1]}")
        return mask

    def with_neighbors(self):
        for run in self.runs:
            repeated_ends = [run[0]] * NEIGHBORS, [run[-1]] * NEIGHBORS
            masks = deque(maxlen=2 * NEIGHBORS + 1)
            for position, number in enumerate([*repeated_ends[0], *run, *repeated_ends[1]]):
                masks.append(self.read(number))
                if len(masks) == masks.maxlen:
                    yield run[position - 2 * NEIGHBORS], masks
