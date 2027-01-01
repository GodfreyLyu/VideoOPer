from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from shared.errors import Stop
from shared.ffmpeg import decode_and_count_frames, probe_media, read_frame_ticks
from shared.wording import counted
from silent_export.film_pictures import film_size
from silent_export.frame_names import name_frames
from silent_export.film_times import FilmTimes
from silent_export.picture_match import PictureMatch, match_pictures

WANTED_COLORS = {"range": "tv", "matrix": "bt709", "primaries": "bt709", "transfer": "bt709"}


@dataclass(frozen=True)
class FilmCheck:
    film: Path
    size: tuple
    numbers: list
    times: FilmTimes
    frame_count: int
    wrong_starts: list
    wrong_lengths: list
    pictures: PictureMatch
    largest_allowed: float
    problems: list


def describe_colors(colors):
    return ", ".join(f"{name} {value or 'unknown'}" for name, value in colors.items())


def check_stream(media, size):
    video = media["video"]
    wanted = [
        (video["codec"] == "h264", f"the codec is {video['codec']}, not h264"),
        (video["pix"] == "yuv420p", f"the pixel format is {video['pix']}, not yuv420p"),
        (video["colors"] == WANTED_COLORS, f"the color tags are not BT.709: {describe_colors(video['colors'])}"),
        (video["size"] == size, "the size is {}x{}, the pictures are {}x{}".format(*video["size"], *size)),
        (video["sar"] in (None, "1:1"), f"the pixels are not square: SAR {video['sar']}"),
        (not media["sound_streams"], "the film has sound"),
    ]
    return [problem for is_right, problem in wanted if not is_right]


def check_decoding(film, frame_count):
    frames, is_clean = decode_and_count_frames(film)
    problems = [] if is_clean else ["the film does not decode cleanly"]
    if frames != frame_count:
        problems.append(f"the film has {counted(frames, 'frame')}, not {frame_count}")
    return frames, problems


def in_seconds(ticks, time_base):
    return None if ticks is None else ticks * time_base


def wrong_frames(numbers, found, time_base, wanted, timescale):
    return [
        number
        for number, ticks, expected in zip(numbers, found, wanted, strict=False)
        if in_seconds(ticks, time_base) != Fraction(expected, timescale)
    ]


def check_times(ticks, numbers, times):
    shown = [ticks.shown_for(frame) for frame in range(len(ticks.times))]
    starts = wrong_frames(numbers, ticks.times, ticks.time_base, times.starts, times.timescale)
    lengths = wrong_frames(numbers, shown, ticks.time_base, times.durations, times.timescale)
    problems = []
    if starts:
        problems.append(f"wrong start time in frame {name_frames(starts)}")
    if lengths:
        problems.append(f"wrong duration in frame {name_frames(lengths)}")
    return starts, lengths, problems


def check_pictures(match, largest_allowed):
    problems = []
    if match.different_frames:
        frames = name_frames(match.different_frames)
        problems.append(f"frame {frames} differs from its picture by more than {largest_allowed:g} levels")
    if match.misplaced_frames:
        frames = name_frames(match.misplaced_frames)
        problems.append(f"frame {frames} looks more like a neighbouring picture than like its own")
    return problems


def read_film(film):
    media = probe_media(film)
    ticks = media["video"] and read_frame_ticks(film)
    if not ticks or not ticks.size:
        raise Stop(f"FFmpeg finds no picture in {film}")
    media["video"]["size"] = ticks.size
    return media, ticks


def check_film(film, pictures, numbers, times, rule):
    media, ticks = read_film(film)
    size = film_size(pictures, numbers[0])
    frame_count, decoding_problems = check_decoding(film, len(numbers))
    wrong_starts, wrong_lengths, time_problems = check_times(ticks, numbers, times)
    match = match_pictures(film, media["video"], pictures, numbers, size, rule)
    problems = [*check_stream(media, size), *decoding_problems, *time_problems]
    problems += check_pictures(match, rule.largest_allowed)
    found = (frame_count, wrong_starts, wrong_lengths, match)
    return FilmCheck(film, media["video"]["size"], numbers, times, *found, rule.largest_allowed, problems)
