import argparse
from dataclasses import asdict
from pathlib import Path

from shared.files import unused_path, write_and_print_report, write_json
from shared.frame_numbers import choose_frame_numbers, parse_frame_range
from shared.picture_difference import DifferenceRule
from shared.pictures_or_video import open_pictures
from shared.project_config import path_in_project
from version_comparison.contact_sheet import write_contact_sheet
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
    parser.add_argument("--frames", type=parse_frame_range, help="compare only these frames, such as 129-278")
    parser.add_argument("--first-frame", type=int, default=0, help="number of the first frame of a video, 0 by default")
    parser.add_argument("--out", help="output folder")
    return parser.parse_args()


def output_folder(options, new_path):
    default = new_path.parent.parent / "review" / f"VERSIONS_{new_path.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def describe_area(area):
    return {
        "name": area.name,
        "frames_with_empty_mask": area.frames_without_area,
        "changed_frames": [asdict(change) for change in area.changed],
    }


def describe_result(old_path, new_path, numbers, changes, rule):
    return {
        "old": path_in_project(old_path),
        "new": path_in_project(new_path),
        "frames": [numbers[0], numbers[-1]],
        "frame_count": len(numbers),
        "lossless": rule.is_exact,
        "largest_difference_allowed": rule.largest_allowed,
        "protected": [describe_area(area) for area in changes.protected],
        "whole_picture": describe_area(changes.whole_picture),
    }


def run():
    options = parse_arguments()
    areas = parse_protected_areas(options.protect)
    old_path, new_path = Path(options.old).resolve(), Path(options.new).resolve()
    old, new = [open_pictures(path, options.first_frame) for path in (old_path, new_path)]
    numbers = choose_frame_numbers(old, new, options.frames)
    rule = DifferenceRule(is_exact=old.is_lossless and new.is_lossless)
    changes = find_version_changes(old, new, numbers, areas, rule)
    result = describe_result(old_path, new_path, numbers, changes, rule)
    out = output_folder(options, new_path)
    out.mkdir(parents=True)
    result["sheet_frames"] = write_contact_sheet(out / "sheet.jpg", old, new, numbers, areas, changes, rule)
    write_json(out / "versions.json", result)
    write_and_print_report(out, report_lines(old_path.name, new_path.name, changes, rule))
    print("Folder: " + path_in_project(out))
