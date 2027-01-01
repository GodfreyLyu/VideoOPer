import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

from shared.files import unused_path, write_and_print_report, write_json
from shared.frame_numbers import choose_frame_numbers, parse_frame_range
from shared.picture_difference import DifferenceRule
from shared.picture_place import parse_picture_place
from shared.picture_size import picture_size
from shared.pictures_or_video import open_pictures
from shared.project_config import path_in_project
from version_comparison.contact_sheet import write_contact_sheet
from version_comparison.old_on_new import place_old_on_new
from version_comparison.protected_areas import parse_protected_areas
from version_comparison.report import report_lines
from version_comparison.version_changes import find_version_changes


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Compare two versions of a film frame by frame and prove that protected areas did not change"
    )
    parser.add_argument("old", help="old version, a folder of numbered pictures or a video")
    parser.add_argument("new", help="new version, a folder of numbered pictures or a video")
    parser.add_argument(
        "--protect",
        action="append",
        default=[],
        metavar="NAME=MASK",
        help="area that must not change: a mask picture for all frames, a folder with a numbered mask for each frame, "
        "or a box as x0,y0,x1,y1. White is protected. Can be given several times",
    )
    parser.add_argument(
        "--old-at",
        type=partial(parse_picture_place, of="the old picture"),
        metavar="LEFT,TOP,WIDTH",
        help="where the old picture sits in the new one, in pixels of the new one, such as 0,280,720. Write a negative "
        "left as --old-at=-40,280,720. Only what it covers is compared",
    )
    parser.add_argument("--frames", type=parse_frame_range, help="compare only these frames, such as 129-278")
    parser.add_argument("--first-frame", type=int, default=0, help="number of the first frame of a video, 0 by default")
    parser.add_argument("--out", help="output folder")
    return parser.parse_args()


def output_folder(options, new_path):
    default = new_path.parent.parent / "review" / f"VERSIONS_{new_path.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def place_old(place, old, new, number):
    if not place:
        return None
    old_size, new_size = [picture_size(next(version.pictures([number]))) for version in (old, new)]
    return place_old_on_new(place, old_size, new_size)


def describe_area(area):
    return {
        "name": area.name,
        "frames_with_empty_mask": area.frames_without_area,
        "changed_frames": [asdict(change) for change in area.changed],
    }


def describe_uncovered(area):
    return [
        {"frame": frame.frame, "pixels_not_covered": area.uncovered[frame.frame], "pixels_compared": frame.area_pixels}
        for frame in area.frames
        if frame.frame in area.uncovered
    ]


def describe_protected(area, old_on_new):
    coverage = {"frames_not_fully_covered": describe_uncovered(area)} if old_on_new else {}
    return describe_area(area) | coverage


def describe_old_on_new(old_on_new):
    if not old_on_new:
        return {}
    return {
        "old_at": old_on_new.place._asdict(),
        "old_scaled": old_on_new.is_scaled,
        "covered_box": old_on_new.covered_box,
        "covered_share": round(float(old_on_new.covered.mean()), 6),
    }


def describe_result(old_path, new_path, numbers, changes, rule):
    return {
        "old": path_in_project(old_path),
        "new": path_in_project(new_path),
        "frames": [numbers[0], numbers[-1]],
        "frame_count": len(numbers),
        "lossless": rule.is_exact,
        "largest_difference_allowed": rule.largest_allowed,
        "protected": [describe_protected(area, changes.old_on_new) for area in changes.protected],
        "whole_picture": describe_area(changes.whole_picture),
        **describe_old_on_new(changes.old_on_new),
    }


def run():
    options = parse_arguments()
    areas = parse_protected_areas(options.protect)
    old_path, new_path = Path(options.old).resolve(), Path(options.new).resolve()
    old, new = [open_pictures(path, options.first_frame) for path in (old_path, new_path)]
    numbers = choose_frame_numbers(old, new, options.frames)
    old_on_new = place_old(options.old_at, old, new, numbers[0])
    is_exact = old.is_lossless and new.is_lossless and not (old_on_new and old_on_new.is_scaled)
    rule = DifferenceRule(is_exact)
    changes = find_version_changes(old, new, numbers, areas, rule, old_on_new)
    result = describe_result(old_path, new_path, numbers, changes, rule)
    out = output_folder(options, new_path)
    out.mkdir(parents=True)
    result["sheet_frames"] = write_contact_sheet(out / "sheet.jpg", old, new, numbers, areas, changes, rule)
    write_json(out / "versions.json", result)
    write_and_print_report(out, report_lines(old_path.name, new_path.name, changes, rule))
    print("Folder: " + path_in_project(out))
