from matte_draft.mask_coverage import LARGEST_STEADY_CHANGE, comparable_neighbors, find_jumps, frames_with_nothing
from shared.frame_numbers import describe_numbers
from shared.picture_size import describe_size
from shared.wording import counted

NOT_CHECKED = (
    "Not checked: whether the foreground is the person, and whether it is complete. "
    "Hair ties, chairs and fingers are often missing without a jump. Look at every mask you use."
)


def headline(coverages):
    empty = frames_with_nothing(coverages)
    if len(empty) == len(coverages):
        return "**Apple Vision found nothing in any frame, so every mask is black.**"
    if empty:
        return (
            f"**Apple Vision found nothing in {len(empty)} of {len(coverages)} frames, so their masks are black: "
            f"{describe_numbers(empty)}.**"
        )
    return "**This is a first draft. Repair it by hand before you use it.**"


def describe_covered_area(coverages):
    shares = [coverage.share for coverage in coverages if coverage.share]
    if not shares:
        return []
    where = "" if len(shares) == len(coverages) else " where something was found"
    return [f"- White covers {min(shares):.1%} to {max(shares):.1%} of the picture{where}", describe_jumps(coverages)]


def describe_left_out_pairs(coverages):
    compared, pairs = len(comparable_neighbors(coverages)), len(coverages) - 1
    if compared == pairs:
        return ""
    return f". Compared {compared} of {pairs} pairs of masks, the others have a gap between them or a black mask"


def describe_jumps(coverages):
    limit = f"{LARGEST_STEADY_CHANGE:.0%} of itself"
    left_out = describe_left_out_pairs(coverages)
    if not comparable_neighbors(coverages):
        return "- Jumps of the covered area were not looked for, because no two masks with white follow each other"
    jumps = find_jumps(coverages)
    if not jumps:
        return f"- The covered area never changes by more than {limit} from one frame to the next{left_out}"
    largest = max(jumps, key=lambda jump: jump.change)
    return (
        f"- The covered area changes by more than {limit} from the frame before in "
        f"{counted(len(jumps), 'frame')}: {describe_numbers(jump.frame for jump in jumps)}. "
        f"Most in frame {largest.frame}, {largest.change:.1%} of itself. Something may be missing or too much there{left_out}"
    )


def report_lines(name, size, coverages):
    numbers = [coverage.frame for coverage in coverages]
    masks = f"- {counted(len(numbers), 'mask')} of {describe_size(size)}, frames {describe_numbers(numbers)}"
    lines = [f"# First draft of a matte: {name}", "", headline(coverages), ""]
    lines += [masks, *describe_covered_area(coverages), ""]
    return [*lines, "Contact sheet: [sheet.jpg](sheet.jpg). What is cut away is pink.", "", NOT_CHECKED]
