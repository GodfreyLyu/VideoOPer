import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from film_join.cut_points import find_cut_points
from film_join.dialogue import Dialogue, prepare_dialogue
from film_join.film import Film
from film_join.film_files import (
    check_picture_is_complete,
    write_dialogue_tracks,
    write_join_record,
    write_pack_config,
    write_preview,
    write_timeline,
)
from film_join.film_renderer import render_film
from film_join.lip_sync import compare_with_clip_sound
from film_join.report import film_overview, list_warnings, seam_report
from film_join.seam_check import check_seams
from film_join.seam_sheet import write_seam_sheet
from film_join.timeline_example import EXAMPLE
from shared.errors import Stop
from shared.files import unused_path, write_and_print_report
from shared.project_config import CONFIG, PROJECT_FOLDER, TOOLS_FOLDER, path_in_project, require_project


@dataclass
class JoinJob:
    file: Path
    film: Film
    dialogue: Dialogue
    warnings: list
    lip_syncs: dict = field(default_factory=dict)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Join the clips of one timeline file and check the seams")
    parser.add_argument("film", nargs="?", help="timeline file, such as EP01/Phase5/edit/film.json")
    parser.add_argument("--example", action="store_true", help="print a sample timeline that explains every item")
    parser.add_argument("--check", action="store_true", help="only check, and list the timeline")
    parser.add_argument("--seams", action="store_true", help="find the closest cut points where clips overlap")
    parser.add_argument("--draft", action="store_true", help="make a quick preview")
    parser.add_argument("--from", dest="start", type=float, help="start of the draft in the film (seconds)")
    parser.add_argument("--to", dest="end", type=float, help="end of the draft in the film (seconds)")
    parser.add_argument("--out", help="output folder")
    options = parser.parse_args()
    if not options.film and not options.example:
        raise Stop("name a film.json, or use --example to see a sample")
    if (options.start is not None or options.end is not None) and not options.draft:
        raise Stop("--from and --to only work together with --draft")
    return options


def check_names(config):
    if not re.fullmatch(CONFIG["episode_pattern"], config.get("episode") or ""):
        raise Stop(f"episode must match {CONFIG['episode_pattern']}, for example EP01")
    if not re.fullmatch(r"[\w-]+", config.get("phase") or ""):
        raise Stop("phase may only contain letters, digits, - and _, for example Phase5")


def apply_color_file(film):
    file = film.config.get("color")
    if not file:
        return
    if not (PROJECT_FOLDER / file).is_file():
        raise Stop(f"cannot find {file} named in color, run match_colors.py first")
    film.apply_color_match(json.loads((PROJECT_FOLDER / file).read_text(encoding="utf-8")))


def find_warnings(film, dialogue):
    warnings = []
    if not film.config.get("color") and film.matched_parts() and len(film.parts) > 1:
        warnings.append("color is empty, so the clips are not color matched")
    lowest, highest = CONFIG["loudness_range"]
    if dialogue.loudness and not lowest < dialogue.loudness.integrated < highest:
        warnings.append(
            f"the dialogue is at {dialogue.loudness.integrated:.1f} LUFS, outside {lowest} to {highest}. "
            "Adjust it with loudness"
        )
    return warnings


def load_job(file, follow_mouths=True):
    film = Film.from_file(file)
    check_names(film.config)
    apply_color_file(film)
    dialogue = prepare_dialogue(film, follow_mouths)
    return JoinJob(file, film, dialogue, find_warnings(film, dialogue))


def draft_interval(options, film):
    first = round((options.start or 0) * film.fps)
    end = min(film.frame_count, round(options.end * film.fps)) if options.end else film.frame_count
    if not 0 <= first < end:
        raise Stop("--from and --to are not valid")
    return first, end


def output_folder(options, film):
    if options.out:
        return unused_path(Path(options.out).resolve())
    phase = PROJECT_FOLDER / film.config["episode"] / film.config["phase"]
    number = 1
    while (folder := phase / f"{'draft' if options.draft else 'film'}_v{number:02d}").exists():
        number += 1
    return folder


def frames_at_seams(film, first, end):
    frames = [frame for part in film.parts[1:] for frame in (part.first_frame - 1, part.first_frame)]
    return [frame for frame in frames if first <= frame < end]


def render_into(folder, picture, film, first, end, is_draft):
    folder.mkdir(parents=True)
    try:
        return render_film(film, picture, first, end, is_draft, frames_at_seams(film, first, end))
    except BaseException:
        if not any(folder.iterdir()):
            folder.rmdir()
        raise


def write_film_records(job, folder, seams):
    lines = job.dialogue.lines
    write_timeline(folder / "Timeline.csv", job.film, lines)
    write_join_record(folder, job, seams)
    if not lines:
        return []
    write_pack_config(folder, job.film, job.file, lines)
    command = f"python3 {TOOLS_FOLDER / 'pack_episode.py'} {path_in_project(folder / 'pack.json')} --by YOUR_NAME"
    return ["", f"After approval, export the final versions and the project zip: `{command}`"]


def join(job, options):
    film = job.film
    first, end = draft_interval(options, film)
    folder = output_folder(options, film)
    picture = folder / ("Draft_Silent.mp4" if options.draft else "Picture.mp4")
    preview = folder / ("Draft.mp4" if options.draft else "Preview.mp4")
    rendered = render_into(folder, picture, film, first, end, options.draft)
    if job.dialogue.lines:
        write_dialogue_tracks(folder, job.dialogue)
        write_preview(preview, picture, folder / "Dialogue.wav", first / film.fps, (end - first) / film.fps)
    check_picture_is_complete(picture, end - first)
    seams = check_seams(film, rendered, first)
    if seams:
        write_seam_sheet(folder / "Joins.jpg", film.fps, seams, rendered.kept)
    report = film_overview(film, job.dialogue, job.lip_syncs)
    report += seam_report(film, seams, job.warnings, preview if job.dialogue.lines else picture)
    if not options.draft:
        report += write_film_records(job, folder, seams)
    write_and_print_report(folder, report)
    print("Folder: " + path_in_project(folder))


def needs_sound_comparison(line):
    return line.lips or (line.mouth is not None and line.mouth.moved_seconds is None)


def run():
    options = parse_arguments()
    if options.example:
        print(EXAMPLE)
        return
    require_project()
    job = load_job(Path(options.film).resolve(), follow_mouths=not options.seams)
    if options.seams:
        print("\n".join(find_cut_points(job.film)))
        return
    lines_to_compare = [line for line in job.dialogue.lines if needs_sound_comparison(line)]
    job.lip_syncs = {line.name: compare_with_clip_sound(job.film, line) for line in lines_to_compare}
    if options.check:
        overview = film_overview(job.film, job.dialogue, job.lip_syncs)
        print("\n".join([*overview, *list_warnings(job.warnings), "Check passed."]))
        return
    join(job, options)
