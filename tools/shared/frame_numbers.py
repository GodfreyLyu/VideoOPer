import re

from shared.errors import Stop


def parse_frame_range(text):
    found = re.fullmatch(r"(\d+)-(\d+)", text)
    if not found or int(found[1]) > int(found[2]):
        raise Stop(f"frames must look like 129-278, not {text}")
    return range(int(found[1]), int(found[2]) + 1)


def describe_numbers(numbers):
    ranges = []
    for number in sorted(numbers):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}–{last}" for first, last in ranges)


def require_numbers(name, available, wanted):
    missing = set(wanted) - set(available)
    if missing:
        raise Stop(f"{name} has no frame {describe_numbers(missing)}")


def choose_frame_numbers(old, new, wanted):
    if wanted is None:
        wanted = sorted({*old.numbers, *new.numbers})
    for version in (old, new):
        require_numbers(version.path, version.numbers, wanted)
    return list(wanted)
