import re
import tempfile
import wave
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from film_join.mouth_alignment import MouthAlignment, align_line_to_mouth
from shared.errors import Stop
from shared.ffmpeg import call_ffmpeg, run_ffmpeg
from shared.project_config import PROJECT_FOLDER
from shared.sound import FULL_SCALE, LOUDEST_SAMPLE, SAMPLE_RATE, audible_range, write_stereo_wav

REQUIRED_ITEMS = ("name", "text", "file")
OPTIONAL_ITEMS = ("at", "pieces", "gain_db", "lips", "follow_mouth")
FADE = round(0.006 * SAMPLE_RATE)
CLEARLY_AUDIBLE = 200
HIGHEST_PEAK = -1.5


@dataclass
class Line:
    name: str
    text: str
    file: str
    lips: bool | str
    samples: np.ndarray
    follows_mouth: bool = False
    mouth: MouthAlignment | None = None

    @property
    def audible_seconds(self):
        return audible_range(abs(self.samples))


@dataclass
class Loudness:
    integrated: float
    peak: float


@dataclass
class Dialogue:
    lines: list
    mix: np.ndarray | None = None
    loudness: Loudness | None = None


def read_recording(file):
    """Lets FFmpeg convert the recording to 48 kHz 16 bit and averages its channels."""
    path = PROJECT_FOLDER / file
    if not path.is_file():
        raise Stop(f"cannot find the sound file {file}")
    with tempfile.TemporaryDirectory(prefix="join_film_") as folder:
        converted = Path(folder) / "recording.wav"
        run_ffmpeg("-i", path, "-map", "0:a:0", "-ar", SAMPLE_RATE, "-c:a", "pcm_s16le", converted)
        with wave.open(str(converted)) as sound:
            samples = np.frombuffer(sound.readframes(sound.getnframes()), "<i2")
            return samples.reshape(-1, sound.getnchannels()).mean(1)


def check_line_items(settings):
    unknown = set(settings) - {*REQUIRED_ITEMS, *OPTIONAL_ITEMS}
    if unknown:
        raise Stop("unknown item in voice: " + ", ".join(sorted(unknown)))
    for item in REQUIRED_ITEMS:
        if not settings.get(item):
            raise Stop(f"one of the lines in voice has no {item}")
    if (settings.get("at") is None) == (not settings.get("pieces")):
        raise Stop(f"{settings['name']} needs either at or pieces")


def cut_piece(name, recording, start, end):
    recording_seconds = len(recording) / SAMPLE_RATE
    end = recording_seconds if end is None else end
    piece = recording[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)].copy()
    if len(piece) < 4 * FADE or end > recording_seconds + 0.002:
        raise Stop(f"{name}: {start} to {end} s is outside the recording ({recording_seconds:.3f} s) or too short")
    piece[:FADE] *= np.linspace(0, 1, FADE)
    piece[-FADE:] *= np.linspace(1, 0, FADE)
    return piece


def place_pieces(name, recording, pieces, film_samples):
    track = np.zeros(film_samples)
    previous_end = 0
    for start, end, film_seconds in pieces:
        piece = cut_piece(name, recording, start, end)
        position = round(film_seconds * SAMPLE_RATE)
        if position < 0 or position + len(piece) > film_samples:
            raise Stop(f"{name} placed at {film_seconds} s runs past the film")
        if position < previous_end - FADE:
            raise Stop(f"the pieces of {name} overlap at {film_seconds} s")
        track[position : position + len(piece)] += piece
        previous_end = position + len(piece)
    return track


def place_line(settings, film_samples, shift_seconds=0):
    check_line_items(settings)
    volume = 10 ** ((settings.get("gain_db") or 0) / 20)
    recording = read_recording(settings["file"]) * volume
    pieces = settings.get("pieces") or [[0, None, settings["at"]]]
    moved = [[start, end, film_seconds + shift_seconds] for start, end, film_seconds in pieces]
    track = place_pieces(settings["name"], recording, moved, film_samples)
    lips, follows_mouth = settings.get("lips") or False, bool(settings.get("follow_mouth"))
    return Line(settings["name"], settings["text"], settings["file"], lips, track, follows_mouth)


def place_line_unmoved(settings, film_samples, alignment, reason):
    alignment.keep_in_place(reason)
    line = place_line(settings, film_samples)
    line.mouth = alignment
    return line


def place_moved_line(settings, film_samples, alignment):
    try:
        return place_line(settings, film_samples, alignment.moved_seconds)
    except Stop:
        return place_line_unmoved(settings, film_samples, alignment, "moving it would run past the film")


def place_line_by_mouth(film, settings, film_samples):
    line = place_line(settings, film_samples)
    if not line.follows_mouth:
        return line
    alignment = align_line_to_mouth(film, line)
    if alignment.moved_seconds is not None:
        line = place_moved_line(settings, film_samples, alignment)
    line.mouth = alignment
    return line


def first_and_last_sound(line):
    audible = np.where(abs(line.samples) > CLEARLY_AUDIBLE)[0]
    return audible[0], audible[-1]


def lines_overlap(line, following):
    return first_and_last_sound(line)[1] > first_and_last_sound(following)[0]


def overlapping_neighbour(lines, index):
    before = lines[index - 1] if index > 0 else None
    after = lines[index + 1] if index + 1 < len(lines) else None
    if before and lines_overlap(before, lines[index]):
        return before
    return after if after and lines_overlap(lines[index], after) else None


def is_moved(line):
    return line.mouth is not None and line.mouth.moved_seconds is not None


def first_overlapping_move(lines):
    for index, line in enumerate(lines):
        neighbour = overlapping_neighbour(lines, index) if is_moved(line) else None
        if neighbour:
            return index, neighbour
    return None


def keep_overlapping_moves_in_place(lines, voice, film_samples):
    while found := first_overlapping_move(lines):
        index, neighbour = found
        reason = f"moving it would overlap {neighbour.name}"
        lines[index] = place_line_unmoved(voice[index], film_samples, lines[index].mouth, reason)
    return lines


def place_lines(film, film_samples, follow_mouths):
    voice = film.config.get("voice") or []
    if not follow_mouths:
        return [place_line(settings, film_samples) for settings in voice]
    lines = [place_line_by_mouth(film, settings, film_samples) for settings in voice]
    return keep_overlapping_moves_in_place(lines, voice, film_samples)


def check_lines_follow_each_other(lines):
    for line, following in pairwise(lines):
        if lines_overlap(line, following):
            raise Stop(f"{line.name} and {following.name} overlap or are not in time order")


def write_dialogue_wav(path, samples):
    if abs(samples).max() > LOUDEST_SAMPLE:
        raise Stop("the dialogue clips when the lines are added up")
    write_stereo_wav(path, np.repeat(np.round(samples).astype("<i2")[:, None], 2, 1))


def measure_loudness(samples):
    """Lets the ebur128 filter of FFmpeg measure the overall loudness."""
    with tempfile.TemporaryDirectory(prefix="join_film_") as folder:
        file = Path(folder) / "dialogue.wav"
        write_dialogue_wav(file, samples)
        messages = call_ffmpeg("-i", file, "-af", "ebur128", "-f", "null", "-").stderr.decode()
    integrated = float(re.findall(r"I:\s*(-?[\d.]+|-inf) LUFS", messages)[-1])
    return Loudness(integrated, float(20 * np.log10(max(1, abs(samples).max()) / FULL_SCALE)))


def add_up(lines):
    return sum(line.samples for line in lines)


def choose_volume(loudness, wanted):
    to_wanted_loudness = 10 ** ((wanted - loudness.integrated) / 20)
    to_highest_peak = 10 ** ((HIGHEST_PEAK - loudness.peak) / 20)
    return min(to_wanted_loudness, to_highest_peak)


def prepare_dialogue(film, follow_mouths=True):
    film_samples = round(film.seconds * SAMPLE_RATE)
    lines = place_lines(film, film_samples, follow_mouths)
    if not lines:
        return Dialogue([])
    check_lines_follow_each_other(lines)
    loudness = measure_loudness(add_up(lines))
    if film.config.get("loudness"):
        volume = choose_volume(loudness, film.config["loudness"])
        for line in lines:
            line.samples = line.samples * volume
        loudness = measure_loudness(add_up(lines))
    return Dialogue(lines, add_up(lines), loudness)
