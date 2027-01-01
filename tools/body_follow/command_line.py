import argparse
from functools import partial
from pathlib import Path

from body_follow.body_parts import parse_body_parts, require_boxes_in_pictures
from body_follow.contact_sheet import write_contact_sheet
from body_follow.finding import CLEAR, CLEAR_FRAMES, list_findings
from body_follow.follow_json import describe_result
from body_follow.follow_measuring import measure_body_follow
from body_follow.placed_pictures import PlacedPictures, picture_size
from body_follow.report import describe_frames, report_lines
from body_follow.source_place import fill_film
from shared.errors import Stop
from shared.files import unused_path, write_and_print_report, write_json
from shared.frame_numbers import choose_frame_numbers, parse_frame_range
from shared.picture_place import PicturePlace, parse_picture_place
from shared.pictures_or_video import open_pictures
from shared.project_config import path_in_project
from shared.video_pictures import VideoPictures


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Check that head, shoulders and chest of a film move with the real body of the source. "
        "Ends with exit code 1 when they clearly do not"
    )
    parser.add_argument("source", help="filmed source, a video or a folder of numbered pictures")
    parser.add_argument("film", help="film to check, a video or a folder of numbered pictures")
    parser.add_argument(
        "--part",
        action="append",
        required=True,
        metavar="NAME=BOX[@BOX]",
        help="part of the body as left,top,right,bottom in pixels of the film. A second box after @ names the area of "
        "the source to compare with when the source does not show the part. Can be given several times",
    )
    parser.add_argument(
        "--source-at",
        type=partial(parse_picture_place, of="the source"),
        metavar="LEFT,TOP,WIDTH",
        help="where the source picture sits in the film, in pixels of the film. It fills the film by default",
    )
    parser.add_argument("--frames", type=parse_frame_range, help="check only these frames, such as 129-278")
    parser.add_argument("--source-first-frame", type=int, default=0, help="number of the first frame of a source video")
    parser.add_argument("--film-first-frame", type=int, default=0, help="number of the first frame of a film video")
    parser.add_argument("--reference", type=int, help="frame in which the boxes fit, the middle one by default")
    parser.add_argument("--out", help="output folder")
    return parser.parse_args()


def output_folder(options, film_path):
    default = film_path.parent.parent / "review" / f"FOLLOW_{film_path.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def choose_reference(wanted, numbers):
    if wanted is None:
        return numbers[len(numbers) // 2]
    if wanted not in numbers:
        raise Stop(f"the reference frame {wanted} is not one of the checked frames {numbers[0]}-{numbers[-1]}")
    return wanted


def place_pictures(source, film, place, number):
    source_size, film_size = picture_size(source, number), picture_size(film, number)
    place = place or fill_film(source_size, film_size)
    film_width = film_size[0]
    whole_film = PicturePlace(0, 0, film_width)
    return (
        PlacedPictures(source, source_size, place, film_width),
        PlacedPictures(film, film_size, whole_film, film_width),
    )


def seconds_of_frames(film, numbers):
    if not isinstance(film, VideoPictures):
        return {}
    times = {number: film.frame_times[number - film.first_number] for number in numbers}
    return {} if None in times.values() else {number: round(float(time), 3) for number, time in times.items()}


def stop_at_clear_mismatch(findings):
    clear = [f"{found.name} in {describe_frames(found)}" for found in findings if found.kind == CLEAR]
    if clear:
        raise Stop(f"the film has a clear mismatch: {'; '.join(clear)}")


def run():
    options = parse_arguments()
    parts = parse_body_parts(options.part)
    source_path, film_path = Path(options.source).resolve(), Path(options.film).resolve()
    source = open_pictures(source_path, options.source_first_frame)
    film = open_pictures(film_path, options.film_first_frame)
    numbers = choose_frame_numbers(source, film, options.frames)
    if len(numbers) < CLEAR_FRAMES:
        raise Stop(f"at least {CLEAR_FRAMES} frames are needed to tell a clear mismatch from a stray frame")
    reference = choose_reference(options.reference, numbers)
    seconds = seconds_of_frames(film, numbers)
    source, film = place_pictures(source, film, options.source_at, reference)
    require_boxes_in_pictures(parts, film.area, source.area)
    follow = measure_body_follow(source, film, parts, numbers, reference)
    findings = list_findings(follow)
    out = output_folder(options, film_path)
    out.mkdir(parents=True)
    sheet_frames = write_contact_sheet(out / "sheet.jpg", source, film, follow, findings)
    details = (follow, findings, reference, sheet_frames, seconds)
    write_json(out / "follow.json", describe_result(source_path, film_path, *details))
    write_and_print_report(out, report_lines(source_path.name, film_path.name, *details))
    print("Folder: " + path_in_project(out))
    stop_at_clear_mismatch(findings)
