import argparse
from pathlib import Path

from matte_draft.contact_sheet import write_contact_sheet
from matte_draft.mask_coverage import frames_with_nothing
from matte_draft.mask_drafting import draft_masks
from matte_draft.report import report_lines
from shared.files import require_free_folder, unused_path, write_and_print_report
from shared.frame_numbers import parse_frame_range, require_numbers
from shared.picture_size import picture_size
from shared.pictures_or_video import open_pictures
from shared.project_config import path_in_project


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Draft a mask of the person and what the person holds for every frame, to be repaired by hand"
    )
    parser.add_argument("source", help="a video or a folder of numbered pictures")
    parser.add_argument("masks", help="new or empty folder for the masks. White is the person")
    parser.add_argument("--frames", type=parse_frame_range, help="draft only these frames, such as 129-278")
    parser.add_argument("--first-frame", type=int, default=0, help="number of the first frame of a video, 0 by default")
    parser.add_argument("--out", help="output folder for the report and the contact sheet")
    return parser.parse_args()


def choose_numbers(source, wanted):
    if wanted is None:
        return source.numbers
    require_numbers(source.path, source.numbers, wanted)
    return list(wanted)


def output_folder(options, masks_folder):
    default = masks_folder.parent.parent / "review" / f"MATTE_{masks_folder.name[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def run():
    options = parse_arguments()
    source_path, masks_folder = Path(options.source).resolve(), Path(options.masks).resolve()
    require_free_folder(masks_folder)
    source = open_pictures(source_path, options.first_frame)
    numbers = choose_numbers(source, options.frames)
    size = picture_size(next(source.pictures(numbers[:1])))
    coverages = draft_masks(source, numbers, size, masks_folder)
    out = output_folder(options, masks_folder)
    out.mkdir(parents=True)
    write_contact_sheet(out / "sheet.jpg", source, numbers, size, masks_folder, frames_with_nothing(coverages))
    write_and_print_report(out, report_lines(source_path.name, size, coverages))
    print("Masks: " + path_in_project(masks_folder))
    print("Folder: " + path_in_project(out))
