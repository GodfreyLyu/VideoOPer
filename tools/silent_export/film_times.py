import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

from shared.errors import Stop
from shared.ffmpeg import read_frame_ticks
from shared.frame_numbers import describe_numbers


@dataclass(frozen=True)
class FilmTimes:
    timescale: int
    durations: list

    @property
    def starts(self):
        return list(accumulate(self.durations[:-1], initial=0))

    @property
    def seconds(self):
        return Fraction(sum(self.durations), self.timescale)


def parse_frame_rate(text):
    found = re.fullmatch(r"([1-9]\d*)(?:/([1-9]\d*))?", text)
    if not found:
        raise Stop(f"the frame rate must be a whole number or a fraction such as 30000/1001, not {text}")
    return Fraction(int(found[1]), int(found[2] or 1))


def times_at_frame_rate(frame_rate, frame_count):
    return FilmTimes(frame_rate.numerator, [frame_rate.denominator] * frame_count)


def require_source_frames(path, ticks, numbers):
    missing = [number for number in numbers if number >= len(ticks.times)]
    if missing:
        raise Stop(f"{path.name} has no frame {describe_numbers(missing)}, it ends at frame {len(ticks.times) - 1}")


def require_usable_lengths(path, numbers, lengths):
    unusable = [number for number, length in zip(numbers, lengths, strict=True) if length is None or length <= 0]
    if unusable:
        raise Stop(f"{path.name} has no usable time for frame {describe_numbers(unusable)}")


def times_of_source(path, numbers):
    if not path.is_file():
        raise Stop(f"cannot find the source video {path}")
    ticks = read_frame_ticks(path)
    require_source_frames(path, ticks, numbers)
    lengths = [ticks.shown_for(number) for number in numbers]
    require_usable_lengths(path, numbers, lengths)
    return FilmTimes(ticks.time_base.denominator, [length * ticks.time_base.numerator for length in lengths])
