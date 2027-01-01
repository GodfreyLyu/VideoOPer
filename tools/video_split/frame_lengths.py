from collections import Counter

from shared.frame_numbers import describe_numbers

MOST_FRAMES_TO_NAME = 10


def seconds_text(ticks, time_base):
    return "an unknown time" if ticks is None else f"{ticks * time_base.numerator}/{time_base.denominator} s"


def describe_exceptions(lengths, usual, time_base):
    others = {}
    for frame, length in lengths.items():
        if length != usual:
            others.setdefault(length, []).append(frame)
    return ", ".join(
        f"{describe_numbers(frames)} ({seconds_text(length, time_base)})" for length, frames in others.items()
    )


def describe_frame_lengths(ticks, frames):
    lengths = {frame: ticks.shown_for(frame) for frame in frames}
    usual, count = Counter(lengths.values()).most_common(1)[0]
    text = seconds_text(usual, ticks.time_base)
    if count == len(frames):
        return f"Every frame lasts {text}"
    if len(frames) - count <= MOST_FRAMES_TO_NAME:
        return f"Frames last {text}, except {describe_exceptions(lengths, usual, ticks.time_base)}"
    known = sorted(length for length in set(lengths.values()) if length is not None)
    shortest, longest = [seconds_text(length, ticks.time_base) for length in (known[0], known[-1])]
    return f"Frames do not last equally long: {len(frames) - count} differ from {text}, from {shortest} to {longest}"
