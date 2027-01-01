from shared.frame_numbers import describe_numbers

MOST_RANGES_TO_NAME = 8


def name_frames(numbers):
    ranges = describe_numbers(numbers).split(", ")
    if len(ranges) <= MOST_RANGES_TO_NAME:
        return ", ".join(ranges)
    return f"{', '.join(ranges[:MOST_RANGES_TO_NAME])} and more ({len(numbers)} frames)"
