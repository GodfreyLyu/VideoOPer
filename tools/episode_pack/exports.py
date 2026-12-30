import csv
import shutil
from concurrent.futures import ThreadPoolExecutor

from episode_pack.comparison_video import export_comparison
from episode_pack.pack_config import file_in_project
from episode_pack.subtitles import read_subtitles, subtitle_file_text
from episode_pack.video_exports import export_film_versions
from shared.errors import Stop
from shared.sound import write_stereo_wav

TIMELINE_COLUMNS = ("type", "name", "source_or_text", "film_in_s", "film_out_s", "note")


def write_sound_files(delivery):
    for track in delivery.dialogue.tracks:
        write_stereo_wav(delivery.folder.sound(track.name), track.samples)
    write_stereo_wav(delivery.folder.sound("Dialogue"), delivery.dialogue.mix)


def write_subtitles(delivery):
    file, cues = delivery.folder.subtitles, delivery.dialogue.cues
    if file.exists():
        if [cue.text for cue in read_subtitles(file)] != [cue.text for cue in cues]:
            raise Stop(f"{file} already exists and differs from this dialogue")
    elif delivery.config.subtitles:
        shutil.copyfile(file_in_project(delivery.config.subtitles), file)
    else:
        file.write_text(subtitle_file_text(cues), encoding="utf-8")


def picture_rows(delivery):
    config = delivery.config
    opening_end, film_end = round(delivery.opening_seconds, 3), round(delivery.picture.seconds, 3)
    note = f"source from {config.source_from_s} s" if config.source else ""
    opening = [("picture", "Opening", config.picture, 0, opening_end, "")] if delivery.opening_frames else []
    return [*opening, ("picture", "Main part", config.picture, opening_end, film_end, note)]


def dialogue_rows(dialogue):
    names = [track.name for track in dialogue.tracks] or [
        f"Line{number}" for number in range(1, len(dialogue.cues) + 1)
    ]
    return [
        ("dialogue", name, cue.text, round(cue.start, 3), round(cue.end, 3), "")
        for name, cue in zip(names, dialogue.cues, strict=True)
    ]


def write_timeline(delivery):
    file = delivery.folder.timeline
    if file.exists():
        return
    if delivery.config.timeline:
        shutil.copyfile(file_in_project(delivery.config.timeline), file)
        return
    with open(file, "x", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(TIMELINE_COLUMNS)
        writer.writerows(picture_rows(delivery) + dialogue_rows(delivery.dialogue))


def export_everything(delivery):
    delivery.folder.create()
    write_sound_files(delivery)
    write_subtitles(delivery)
    write_timeline(delivery)
    with ThreadPoolExecutor(2) as pool:
        exports = [pool.submit(export_film_versions, delivery)]
        if delivery.source:
            exports.append(pool.submit(export_comparison, delivery))
        for export in exports:
            export.result()
