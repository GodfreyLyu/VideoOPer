import argparse
from pathlib import Path

import numpy as np

from color_match.color_measuring import measure_reference
from color_match.color_settings import read_color_settings
from color_match.comparison_board import write_comparison_board
from color_match.grade_solver import solve_grades
from color_match.report import report_lines
from film_join.film import Film
from film_join.film_renderer import render_film
from shared.errors import Stop
from shared.files import unused_path, write_and_print_report, write_json
from shared.project_config import CONFIG_NAME, path_in_project


def parse_arguments():
    parser = argparse.ArgumentParser(description="Bring the colors of all clips to one reference picture")
    parser.add_argument("target", help="film.json, or one video clip")
    parser.add_argument("--ref", help="reference: an image or video@seconds")
    parser.add_argument("--apply", action="store_true", help="for a single clip, write the graded clip")
    parser.add_argument("--out", help="output folder, by default a new one next to the input")
    return parser.parse_args()


def rounded_colors(colors):
    return {
        item: [None if np.isnan(value) else round(float(value), 4) for value in np.atleast_1d(values)]
        for item, values in colors.items()
    }


def rounded_halves(measured):
    return {name: [rounded_colors(half) for half in halves] for name, halves in measured.items()}


def describe_solution(film, reference, settings, solution):
    return {
        "reference": reference or "average of all clips, weighted by length",
        "settings": settings,
        "target": rounded_colors(solution.target),
        "grade": solution.grades,
        "files": {part.name: part.sha256 for part in film.matched_parts()},
        "measured": rounded_halves(solution.before),
        "after": rounded_halves(solution.after),
        "notes": solution.notes,
    }


def next_step_for_film(film, out):
    left_out = [part.name for part in film.parts if part not in film.matched_parts()]
    lines = ["", "Shots left out: " + ", ".join(left_out)] if left_out else []
    color_file = path_in_project(out / "color.json")
    return [*lines, "", f'Next: put `"color": "{color_file}"` in film.json, then run join_film.py.']


def write_graded_clip(film, result, out, clip_path):
    file = out / f"{clip_path.stem}_Color.mp4"
    film.apply_color_match(result)
    render_film(film, file)
    return ["", f"Graded clip: [{file.name}]({file.name}), with the same frames and timing as the original clip."]


def output_folder(options, target, is_single_clip):
    default = target.parent / "color"
    if is_single_clip:
        default = target.parent.parent / "review" / f"COLOR_{target.stem[:40]}"
    return unused_path(Path(options.out).resolve() if options.out else default)


def check_request(film, settings, reference, is_single_clip):
    if not settings["patches"]:
        raise Stop(f"first add at least one sample area to color_match.patches in {CONFIG_NAME}, see docs/config.md")
    if is_single_clip and not reference:
        raise Stop("a single clip needs a reference, add --ref approved.mp4@seconds or an image")
    if not film.matched_parts():
        raise Stop("there is no clip to match")


def run():
    options = parse_arguments()
    target = Path(options.target).resolve()
    is_single_clip = target.suffix.lower() != ".json"
    film = Film.from_clip(target) if is_single_clip else Film.from_file(target)
    film_settings = film.config.get("color_match") or {}
    settings = read_color_settings(film_settings)
    reference = options.ref or film_settings.get("reference")
    check_request(film, settings, reference, is_single_clip)
    reference_colors, reference_picture = measure_reference(reference, settings) if reference else (None, None)
    solution = solve_grades(film, settings, reference_colors)
    result = describe_solution(film, reference, settings, solution)
    out = output_folder(options, target, is_single_clip)
    out.mkdir(parents=True)
    write_json(out / "color.json", result)
    write_comparison_board(out / "board.jpg", film, solution.grades, settings, reference_picture)
    lines = report_lines(target.name, reference, solution, settings)
    if not is_single_clip:
        lines += next_step_for_film(film, out)
    elif options.apply:
        lines += write_graded_clip(film, result, out, target)
    else:
        lines += ["", "When you are happy with it, add --apply to write the graded clip."]
    write_and_print_report(out, lines)
    print("Folder: " + path_in_project(out))
