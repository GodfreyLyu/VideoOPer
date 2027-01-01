import argparse
from pathlib import Path

from outline_check.contact_sheet import write_contact_sheet
from outline_check.film import Film, confirm_with_film
from outline_check.flashes import check_outline
from outline_check.mask_folder import MaskFolder
from outline_check.outline_json import describe_result
from outline_check.report import report_lines
from shared.errors import Stop
from shared.files import unused_path, write_and_print_report, write_json
from shared.frame_numbers import parse_frame_range
from shared.pictures_or_video import open_pictures
from shared.project_config import path_in_project


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Find places in the masks of a cut out person that are wrong for only one or two frames"
    )
    parser.add_argument("masks", help="folder of numbered masks, white is the person")
    parser.add_argument(
        "--film",
        help="pictures the masks were made from, a video or a folder of numbered pictures. Shown on the sheet, and a "
        "place where this picture stands still is never taken for motion",
    )
    parser.add_argument("--film-first-frame", type=int, default=0, help="number of the first frame of a film video")
    parser.add_argument("--frames", type=parse_frame_range, help="check only these frames, such as 129-278")
    parser.add_argument("--out", help="output folder")
    return parser.parse_args()


def output_folder(options, masks_path):
    default = masks_path.parent.parent / "review" / f"OUTLINE_{masks_path.name[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def open_masks(path, wanted):
    if not path.is_dir():
        raise Stop(f"{path} is not a folder of numbered masks")
    return MaskFolder(path, wanted)


def open_film(path, first_frame, masks):
    return Film(open_pictures(Path(path).resolve(), first_frame), masks) if path else None


def run():
    options = parse_arguments()
    masks_path = Path(options.masks).resolve()
    masks = open_masks(masks_path, options.frames)
    film = open_film(options.film, options.film_first_frame, masks)
    check = check_outline(masks)
    if film:
        confirm_with_film(check, film, masks.runs)
    out = output_folder(options, masks_path)
    out.mkdir(parents=True)
    has_sheet = write_contact_sheet(out / "sheet.jpg", check, masks, film)
    write_json(out / "outline.json", describe_result(masks_path, masks, check, film))
    write_and_print_report(out, report_lines(masks_path.name, masks, check, has_sheet, has_film=film is not None))
    print("Folder: " + path_in_project(out))
