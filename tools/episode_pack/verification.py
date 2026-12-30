import datetime
import re
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from episode_pack.comparison_video import COMPARISON_SIZE
from episode_pack.delivery_folder import COMPARISON, OPENING, SILENT, SILENT_OPENING, WITH_SOUND
from episode_pack.dialogue_tracks import read_stereo_wav
from shared.errors import Stop
from shared.ffmpeg import (
    call_ffmpeg,
    count_decoded_frames,
    decodes_without_errors,
    probe_media,
    run_ffmpeg,
)
from shared.project_config import CONFIG
from shared.sound import FULL_SCALE, SAMPLE_RATE, SILENCE

LARGEST_OFFSET = 0.005
LOWEST_CORRELATION = 0.99
MUST_NOT_FAIL = ("picture_same_as_approved", "sound_and_silent_same_frames", "lines_sum_to_mix")
NOT_CHECKED = ["listening by ear", "watching at normal speed", "playback on a phone or in an editor"]


class ExpectedVideo(NamedTuple):
    frames: int
    has_sound: bool
    size: list


def current_time():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def expected_video(delivery, version):
    frames = delivery.opening_frames if version in (OPENING, SILENT_OPENING) else delivery.picture.frame_count
    size = COMPARISON_SIZE if version == COMPARISON else CONFIG["size"]
    return ExpectedVideo(frames, version in (OPENING, WITH_SOUND), size)


def describe_video(video):
    width, height = video["size"]
    return f"{video['codec']} {width}x{height} {video['fps']:g}"


def inspect_video(path):
    media = probe_media(path)
    frames, has_sound = count_decoded_frames(path), bool(media["sound_streams"])
    decodes_cleanly = decodes_without_errors(path)
    record = {
        "frames": frames,
        "sound": has_sound,
        "video": describe_video(media["video"]),
        "decodes_cleanly": decodes_cleanly,
    }
    return record, ExpectedVideo(frames, has_sound, media["video"]["size"]), decodes_cleanly


def inspect_videos(delivery):
    records, problems = {}, []
    paths = [delivery.folder.video(version) for version in delivery.versions]
    with ThreadPoolExecutor(3) as pool:
        for version, (record, found, is_clean) in zip(delivery.versions, pool.map(inspect_video, paths), strict=True):
            records[version] = record
            if found != expected_video(delivery, version) or not is_clean:
                problems.append(f"{version} {record}")
    return records, problems


def picture_hash(path):
    """Lets FFmpeg compute the SHA-256 of the encoded picture stream."""
    return run_ffmpeg("-i", path, "-map", "0:v:0", "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-")


def have_same_picture(path, other):
    return picture_hash(path) == picture_hash(other)


def sound_versions_match_silent_ones(delivery):
    video = delivery.folder.video
    if not have_same_picture(video(WITH_SOUND), video(SILENT)):
        return False
    return not delivery.opening_frames or have_same_picture(video(OPENING), video(SILENT_OPENING))


def exported_lines_add_up(delivery):
    if not delivery.dialogue.tracks:
        return None
    exported = [read_stereo_wav(delivery.folder.sound(track.name)) for track in delivery.dialogue.tracks]
    return bool((sum(exported) == delivery.dialogue.mix).all())


def decode_sound(path):
    """Lets FFmpeg decode the sound of the video to one channel."""
    return np.frombuffer(run_ffmpeg("-i", path, "-vn", "-ac", "1", "-ar", SAMPLE_RATE, "-f", "f32le", "-"), np.float32)


def find_offset(sound, dialogue):
    length = len(sound)
    spectrum = np.fft.rfft(sound, 2 * length) * np.fft.rfft(dialogue, 2 * length).conj()
    offset = int(np.fft.irfft(spectrum).argmax())
    return offset - 2 * length if offset > length else offset


def compare_sound_with_dialogue(version, sound, dialogue):
    length = min(len(sound), len(dialogue))
    sound, dialogue = sound[:length], dialogue[:length]
    if not abs(dialogue).max() > SILENCE:
        return {f"{version}_audio": "no dialogue in this part"}, []
    offset = find_offset(sound, dialogue)
    correlation = round(float(np.corrcoef(sound, dialogue)[0, 1]), 5)
    results = {
        f"{version}_audio_offset_ms": round(offset / SAMPLE_RATE * 1000, 3),
        f"{version}_audio_correlation": correlation,
    }
    if abs(offset) > SAMPLE_RATE * LARGEST_OFFSET or correlation < LOWEST_CORRELATION:
        return results, [f"the sound of {version} is not aligned with the dialogue"]
    return results, []


def check_sound(delivery):
    dialogue = delivery.dialogue.mix.mean(1) / FULL_SCALE
    results, problems = {}, []
    for version in (WITH_SOUND, *([OPENING] if delivery.opening_frames else [])):
        sound = decode_sound(delivery.folder.video(version))
        version_results, version_problems = compare_sound_with_dialogue(version, sound, dialogue)
        results |= version_results
        problems += version_problems
    return results, problems


def measure_loudness(path):
    """Lets the ebur128 filter of FFmpeg measure the overall loudness and the true peak."""
    messages = call_ffmpeg("-i", path, "-af", "ebur128=peak=true", "-vn", "-f", "null", "-").stderr.decode()
    summary = messages.split("Summary:")[1]
    integrated, peak = [float(re.search(label + r"\s+(-?[\d.]+)", summary)[1]) for label in ("I:", "Peak:")]
    return {"loudness_LUFS": integrated, "true_peak_dBFS": peak}


def describe_cues(cues):
    return [{"start_s": round(cue.start, 3), "end_s": round(cue.end, 3), "text": cue.text} for cue in cues]


def verify_delivery(delivery):
    checked_at = current_time()
    videos, video_problems = inspect_videos(delivery)
    sound, sound_problems = check_sound(delivery)
    results = {
        "checked_at": checked_at,
        "files": videos,
        "picture_same_as_approved": have_same_picture(delivery.folder.video(SILENT), delivery.picture.path),
        "sound_and_silent_same_frames": sound_versions_match_silent_ones(delivery),
        "lines_sum_to_mix": exported_lines_add_up(delivery),
        **sound,
        **measure_loudness(delivery.folder.video(WITH_SOUND)),
        "dialogue_cues": describe_cues(delivery.dialogue.cues),
    }
    if delivery.source:
        results["source_shorter_than_film_s"] = round(delivery.source.missing_seconds, 3)
    results["not_checked"] = NOT_CHECKED
    problems = video_problems + sound_problems + [name for name in MUST_NOT_FAIL if results[name] is False]
    if problems:
        raise Stop("verification failed: " + "; ".join(problems))
    return results
