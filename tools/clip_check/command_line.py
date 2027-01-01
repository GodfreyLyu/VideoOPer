import argparse
from pathlib import Path

import numpy as np

from clip_check.background_match import match_background
from clip_check.clip_frames import ClipFrames, shared_duration
from clip_check.contact_sheet import write_contact_sheet
from clip_check.framing import check_framing
from clip_check.hand_area import find_hand_area, parse_hand_area
from clip_check.hand_position import compare_hand_position
from clip_check.hand_timing import compare_hand_timing
from clip_check.mouth_movement import compare_mouth_movement
from clip_check.person_size import compare_person_size
from clip_check.picture_stability import check_picture_stability
from clip_check.report import report_lines
from clip_check.suspects import Suspects
from shared.errors import Stop
from shared.ffmpeg import delivered_picture_size, probe_media
from shared.files import sha256_of, unused_path, write_and_print_report, write_json
from shared.missing_values import missing_values_allowed
from shared.measuring_canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from shared.project_config import CONFIG, PROJECT_FOLDER, path_in_project

SOURCE_FRAME_RATE = 30
MOST_LENGTH_DIFFERENCE = 1


def default_face_reference():
    references = CONFIG["face"]["refs"]
    return str(PROJECT_FOLDER / references[0]) if references else "none"


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compare a returned clip with its source and list suspect moments")
    parser.add_argument("clip")
    parser.add_argument("source", nargs="?")
    parser.add_argument("--no-source", action="store_true", help="for shots without source footage")
    parser.add_argument("--from", dest="start", type=float, help="start in the source (seconds)")
    parser.add_argument("--to", dest="end", type=float, help="end in the source (seconds)")
    parser.add_argument(
        "--match",
        metavar="APPROVED.mp4@SECONDS",
        help="compare background size, position and brightness with an approved clip",
    )
    parser.add_argument(
        "--hands",
        type=parse_hand_area,
        help=f"area of the hands as x0,y0,x1,y1 (in {CANVAS_WIDTH}x{CANVAS_HEIGHT}), "
        "for when they are not found automatically",
    )
    parser.add_argument(
        "--face-ref",
        default=default_face_reference(),
        help="face reference image, by default the first one in videooper.json, none to skip",
    )
    parser.add_argument("--no-stretch", action="store_true", help="do not stretch the clip to the length of the source")
    parser.add_argument("--out", help="output folder")
    options = parser.parse_args()
    if bool(options.source) == options.no_source:
        raise Stop("name the source footage, or use --no-source")
    return options


def choose_source_interval(options, clip_duration):
    source_duration = probe_media(options.source)["duration"]
    start, end = options.start or 0, options.end or source_duration
    if not 0 <= start < end <= source_duration + 0.1:
        raise Stop(f"the source is only {source_duration} s long, so {start} to {end} is not valid")
    is_guess = options.start is None or options.end is None
    if is_guess and abs(end - start - clip_duration) > MOST_LENGTH_DIFFERENCE:
        raise Stop(
            f"the source is {end - start:.2f} s and the clip {clip_duration:.2f} s, too far apart. "
            "Give the range with --from and --to"
        )
    return start, end


def existing_face_reference(name):
    return Path(name) if name != "none" and Path(name).exists() else None


def output_folder(options, clip_path):
    default = clip_path.parent.parent / "review" / f"QC_{clip_path.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def compare_body(source, clip, suspects):
    duration = shared_duration(source, clip)
    times = np.arange(0.05, duration - 0.03, 0.1)
    source_joints = source.joints[source.frames_at(times)]
    clip_joints = clip.joints[clip.frames_at(times)]
    with missing_values_allowed():
        hands = compare_hand_position(times, source_joints, clip_joints, duration, suspects)
        return hands | compare_person_size(times, source_joints, clip_joints, duration, suspects)


def compare_with_source(source, clip, hand_area, suspects):
    return {
        "timing": compare_hand_timing(source, clip, hand_area, suspects),
        "position": compare_body(source, clip, suspects),
        "lips": compare_mouth_movement(source, clip, suspects),
    }


def describe_input(path, media, clip):
    return {
        "clip": path_in_project(path),
        "clip_sha256": sha256_of(path),
        "clip_info": media["video"] | {"size": delivered_picture_size(path)},
        "clip_frames": clip.count,
        "clip_duration_s": media["duration"],
    }


def describe_source(options, interval, clip, clip_duration):
    return {
        "source": path_in_project(options.source),
        "source_interval_s": list(interval),
        "stretch": round(clip.duration / clip_duration, 4),
    }


def check_clip(options, clip_path, media, interval):
    out = output_folder(options, clip_path)
    is_stretched = interval and not options.no_stretch
    duration = interval[1] - interval[0] if is_stretched else media["duration"]
    clip = ClipFrames(clip_path, duration)
    result = describe_input(clip_path, media, clip)
    source, suspects = None, Suspects()
    if interval:
        source = ClipFrames(options.source, interval[1] - interval[0], interval, SOURCE_FRAME_RATE)
        result |= describe_source(options, interval, clip, media["duration"])
    hand_area = options.hands or find_hand_area(source or clip)
    result["hand_box"] = hand_area
    if source:
        result |= compare_with_source(source, clip, hand_area, suspects)
    result["steady"] = check_picture_stability(clip, source, hand_area, suspects)
    result["sights"] = check_framing(clip, source, suspects)
    if options.match:
        result["match"] = match_background(clip, options.match)
    result["suspects"] = suspects.in_time_order()
    out.mkdir(parents=True)
    result["sheet_suspect_times"] = write_contact_sheet(
        out / "sheet.jpg",
        clip,
        source,
        hand_area,
        result["suspects"],
        options.start or 0,
        clip_path.stem,
        existing_face_reference(options.face_ref),
    )
    return out, result


def run():
    options = parse_arguments()
    clip_path = Path(options.clip).resolve()
    media = probe_media(clip_path)
    if not media["video"]:
        raise Stop("the new clip has no picture")
    interval = choose_source_interval(options, media["duration"]) if options.source else None
    out, result = check_clip(options, clip_path, media, interval)
    write_json(out / "qc.json", result)
    write_and_print_report(out, report_lines(clip_path.name, result, not options.no_stretch))
    print("Folder: " + path_in_project(out))
