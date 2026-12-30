import csv

from film_join.dialogue import write_dialogue_wav
from shared.errors import Stop
from shared.ffmpeg import decode_and_count_frames, run_ffmpeg
from shared.files import sha256_of, write_json
from shared.project_config import path_in_project
from shared.wording import counted

TIMELINE_COLUMNS = ("type", "name", "source_or_text", "film_in_s", "film_out_s", "note")


def write_dialogue_tracks(folder, dialogue):
    for line in dialogue.lines:
        write_dialogue_wav(folder / f"{line.name}.wav", line.samples)
    write_dialogue_wav(folder / "Dialogue.wav", dialogue.mix)


def write_preview(file, picture, dialogue_file, start, seconds):
    """Lets FFmpeg add the dialogue to the finished picture without encoding the picture again."""
    inputs = ("-i", picture, "-ss", start, "-i", dialogue_file, "-map", "0:v:0", "-map", "1:a:0")
    encoding = ("-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", seconds, "-map_metadata", "-1")
    run_ffmpeg("-n", *inputs, *encoding, "-movflags", "+faststart", file)


def check_picture_is_complete(picture, expected):
    frames, decodes_cleanly = decode_and_count_frames(picture)
    if frames != expected or not decodes_cleanly:
        raise Stop(f"the joined picture is incomplete: {counted(frames, 'frame')}, {expected} expected")


def picture_row(film, part):
    start, end = part.first_frame / film.fps, part.end_frame / film.fps
    note = f"clip from {part.clip_start} s"
    if part.source:
        note = f"source {film.source_seconds(start):.2f}-{film.source_seconds(end):.2f} s"
    return "picture", part.name, part.file, round(start, 3), round(end, 3), note


def mouth_note(line):
    if not line.mouth:
        return ""
    if line.mouth.moved_seconds is None:
        return f"watch the lips: {line.mouth.reason}"
    return f"moved {line.mouth.moved_seconds:+.3f} s to follow the mouth"


def dialogue_row(line):
    start, end = line.audible_seconds
    return "dialogue", line.name, line.text, round(start, 3), round(end, 3), mouth_note(line)


def write_timeline(file, film, lines):
    with open(file, "x", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(TIMELINE_COLUMNS)
        writer.writerows(picture_row(film, part) for part in film.parts)
        writer.writerows(dialogue_row(line) for line in lines)


def files_needed_to_join_again(film, film_file, lines):
    config = film.config
    color = [config["color"]] if config.get("color") else []
    clips, recordings = [part.file for part in film.parts], [line.file for line in lines]
    files = [path_in_project(film_file), *color, *clips, *recordings, *(config.get("project_files") or [])]
    return list(dict.fromkeys(files))


def write_pack_config(folder, film, film_file, lines):
    write_json(
        folder / "pack.json",
        {
            "episode": film.config["episode"],
            "phase": film.config["phase"],
            "picture": path_in_project(folder / "Picture.mp4"),
            "opening_s": film.main_start_seconds,
            "lines": [
                {"name": line.name, "text": line.text, "file": path_in_project(folder / f"{line.name}.wav")}
                for line in lines
            ],
            "dialogue": path_in_project(folder / "Dialogue.wav"),
            "subtitles": None,
            "timeline": path_in_project(folder / "Timeline.csv"),
            "source": film.config.get("source"),
            "source_from_s": film.source_start,
            "project_files": files_needed_to_join_again(film, film_file, lines),
        },
    )


def describe_part(part):
    return {
        "name": part.name,
        "file": part.file,
        "sha256": part.sha256,
        "film": [part.first_frame, part.end_frame],
        "clip_frames": [part.first_clip_frame, part.last_clip_frame],
        "ease_px": part.ease_pixels,
    }


def describe_mouth_alignments(lines):
    return {line.name: line.mouth.as_json() for line in lines if line.mouth}


def write_join_record(folder, job, seams):
    film, loudness = job.film, job.dialogue.loudness
    write_json(
        folder / "join.json",
        {
            "film": path_in_project(job.file),
            "film_sha256": sha256_of(job.file),
            "picture_sha256": sha256_of(folder / "Picture.mp4"),
            "frames": film.frame_count,
            "fps": film.fps,
            "parts": [describe_part(part) for part in film.parts],
            "joins": seams,
            "lips": {name: sync and sync.as_json() for name, sync in job.lip_syncs.items()},
            "mouth": describe_mouth_alignments(job.dialogue.lines),
            "dialogue_level": loudness and [loudness.integrated, loudness.peak],
            "warnings": job.warnings,
        },
    )
