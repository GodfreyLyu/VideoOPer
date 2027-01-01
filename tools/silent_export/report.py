from dataclasses import asdict

from shared.project_config import path_in_project
from shared.wording import counted
from silent_export.frame_names import name_frames

NOT_CHECKED = (
    "Not checked: whether the pictures themselves are right, small differences inside a block, a small shift of "
    "brightness or color over the whole picture, color detail finer than yuv420p holds, and playback in a player "
    "or editor. Watch the film at normal speed."
)


def headline(result):
    if result.problems:
        kept = "" if result.film.is_file() else " No film was written."
        return f"**The film failed the check.{kept}**"
    return f"**The film is correct in all {counted(len(result.numbers), 'frame')}.**"


def describe_film(result):
    width, height = result.size
    first, last = result.numbers[0], result.numbers[-1]
    return [
        f"- Picture size {width}x{height}, {counted(result.frame_count, 'frame')} in the film",
        f"- Pictures {first} to {last}. Frame numbers in this report are picture numbers",
        f"- Wanted length {float(result.times.seconds):.3f} s, times in ticks of 1/{result.times.timescale} s",
        f"- Wrong start times: {name_frames(result.wrong_starts) or 'none'}",
        f"- Wrong durations: {name_frames(result.wrong_lengths) or 'none'}",
    ]


def describe_pictures(result):
    match = result.pictures
    if match.largest_difference is None:
        return ["- No frame was compared with its picture"]
    return [
        f"- Largest difference from a picture as yuv420p can show it: {match.largest_difference:g} levels in "
        f"frame {match.worst_frame}, averaged over blocks of 16x16 pixels, {result.largest_allowed:g} allowed"
    ]


def report_lines(result):
    lines = [f"# Silent film: {result.film.name}", "", headline(result), ""]
    lines += [f"- {problem}" for problem in result.problems] + ([""] if result.problems else [])
    return [*lines, *describe_film(result), *describe_pictures(result), "", NOT_CHECKED]


def describe_result(result):
    return {
        "film": path_in_project(result.film),
        "size": list(result.size),
        "frames": [result.numbers[0], result.numbers[-1]],
        "frame_count": result.frame_count,
        "timescale": result.times.timescale,
        "durations": result.times.durations,
        "wrong_start_times": result.wrong_starts,
        "wrong_durations": result.wrong_lengths,
        "largest_difference_allowed": result.largest_allowed,
        "pictures": asdict(result.pictures),
        "problems": result.problems,
    }
