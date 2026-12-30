import re
import wave
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from episode_pack.pack_config import file_in_project
from episode_pack.subtitles import Cue, read_subtitles
from shared.errors import Stop
from shared.sound import FULL_SCALE, LOUDEST_SAMPLE, SAMPLE_RATE, SILENCE, audible_range

STEREO_16_BIT = (2, 2, SAMPLE_RATE)


@dataclass
class Track:
    name: str
    text: str
    samples: np.ndarray


@dataclass
class Dialogue:
    tracks: list
    mix: np.ndarray
    cues: list


def read_stereo_wav(path):
    try:
        with wave.open(str(path)) as sound:
            if (sound.getnchannels(), sound.getsampwidth(), sound.getframerate()) != STEREO_16_BIT:
                raise Stop(f"{path} is not 48 kHz stereo 16 bit")
            return np.frombuffer(sound.readframes(sound.getnframes()), "<i2").reshape(-1, 2).astype(int)
    except (wave.Error, EOFError) as error:
        raise Stop(f"{path} is not a usable WAV: {error}") from error


def audible_seconds(samples):
    return audible_range(abs(samples).max(1))


def add_up(tracks):
    return sum(track.samples for track in tracks)


def check_length_and_sound(name, samples, picture):
    if abs(len(samples) - round(picture.seconds * SAMPLE_RATE)) > SAMPLE_RATE / picture.frame_rate:
        raise Stop(
            f"{name} is {len(samples) / SAMPLE_RATE:.3f} s and the film {picture.seconds:.3f} s, "
            "they must be the same length"
        )
    if audible_seconds(samples) is None:
        raise Stop(f"{name} is silent")


def mix_tracks(tracks, given_mix):
    if not tracks:
        return given_mix
    mix = add_up(tracks)
    if given_mix is not None and (len(given_mix) != len(mix) or (given_mix != mix).any()):
        raise Stop("dialogue does not equal the sum of the lines")
    if abs(mix).max() > LOUDEST_SAMPLE:
        raise Stop("the sound clips when the lines are added up")
    return mix


def texts_without_spaces(cues):
    return [re.sub(r"\s", "", cue.text) for cue in cues]


def check_subtitles_match_sound(cues, mix, film_seconds):
    for cue in cues:
        if not 0 <= cue.start < cue.end <= film_seconds + 0.01:
            raise Stop(f"the subtitle '{cue.text}' runs outside the film")
        samples = mix[int(cue.start * SAMPLE_RATE) : int(cue.end * SAMPLE_RATE)]
        if not len(samples) or abs(samples).max() < SILENCE * FULL_SCALE:
            raise Stop(f"there is no sound during the subtitle '{cue.text}'")


def check_time_order(cues):
    if sorted(cues) != cues or any(cue.end > following.start + 0.001 for cue, following in pairwise(cues)):
        raise Stop("the dialogue or subtitles are not in time order or overlap")


def find_cues(config, tracks, mix, film_seconds):
    cues = [Cue(*audible_seconds(track.samples), track.text) for track in tracks]
    if config.subtitles:
        subtitles = read_subtitles(file_in_project(config.subtitles))
        if tracks and texts_without_spaces(subtitles) != texts_without_spaces(cues):
            raise Stop("the text or order of the subtitles differs from lines")
        check_subtitles_match_sound(subtitles, mix, film_seconds)
        cues = subtitles
    check_time_order(cues)
    return cues


def load_dialogue(config, picture):
    tracks = [
        Track(line["name"], line["text"], read_stereo_wav(file_in_project(line["file"]))) for line in config.lines
    ]
    given_mix = read_stereo_wav(file_in_project(config.dialogue)) if config.dialogue else None
    for track in tracks:
        check_length_and_sound(track.name, track.samples, picture)
    if given_mix is not None:
        check_length_and_sound("dialogue", given_mix, picture)
    mix = mix_tracks(tracks, given_mix)
    return Dialogue(tracks, mix, find_cues(config, tracks, mix, picture.seconds))
