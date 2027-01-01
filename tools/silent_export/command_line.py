import argparse
from pathlib import Path

from shared.errors import Stop
from shared.files import unused_path, write_and_print_report, write_json
from shared.frame_numbers import parse_frame_range
from shared.picture_difference import DifferenceRule
from shared.project_config import path_in_project
from silent_export.film_check import check_film
from silent_export.film_export import export_film
from silent_export.film_pictures import film_frame_numbers, open_film_pictures
from silent_export.film_times import parse_frame_rate, times_at_frame_rate, times_of_source
from silent_export.report import describe_result, report_lines


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Encode numbered pictures as a silent film and check every frame of the finished file"
    )
    parser.add_argument("pictures", help="folder of numbered pictures")
    parser.add_argument("film", help="the film to write, or to check with --check, ending in .mp4")
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--times", metavar="SOURCE_VIDEO", help="frame n lasts as long as frame n of this video")
    timing.add_argument("--fps", type=parse_frame_rate, help="constant frame rate, such as 30, 60 or 24000/1001")
    parser.add_argument("--frames", type=parse_frame_range, help="use only these frames, such as 0-804")
    parser.add_argument("--check", action="store_true", help="only check an existing film")
    parser.add_argument("--out", help="output folder for the report")
    return parser.parse_args()


def require_film_path(film, only_check):
    if film.suffix.lower() != ".mp4":
        raise Stop(f"the film must end in .mp4, not {film.name}")
    if only_check and not film.is_file():
        raise Stop(f"cannot find the film {film}")
    if not only_check and film.exists():
        raise Stop(f"{film} already exists. Give another name, no film is overwritten")


def choose_times(options, numbers):
    if options.times:
        return times_of_source(Path(options.times).resolve(), numbers)
    return times_at_frame_rate(options.fps, len(numbers))


def output_folder(options, film):
    default = film.parent.parent / "review" / f"EXPORT_{film.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def write_results(folder, result):
    folder.mkdir(parents=True)
    write_json(folder / "export.json", describe_result(result))
    write_and_print_report(folder, report_lines(result))
    print("Folder: " + path_in_project(folder))


def run():
    options = parse_arguments()
    film = Path(options.film).resolve()
    require_film_path(film, options.check)
    pictures = open_film_pictures(Path(options.pictures).resolve())
    numbers = film_frame_numbers(pictures, options.frames)
    times = choose_times(options, numbers)
    rule = DifferenceRule(is_exact=False)
    if options.check:
        result = check_film(film, pictures, numbers, times, rule)
    else:
        result = export_film(film, pictures, numbers, times, rule)
    write_results(output_folder(options, film), result)
    if result.problems:
        written = "" if options.check else ". No film was written"
        raise Stop("the film failed the check: " + "; ".join(result.problems) + written)
