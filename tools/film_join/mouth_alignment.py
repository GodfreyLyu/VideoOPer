from dataclasses import dataclass, field

import numpy as np

from film_join.lip_sync import part_with_line
from film_join.mouth_on_screen import mouth_opening_on_screen
from film_join.speech_envelope import speech_envelope
from shared.curve_matching import correlation, correlation_by_shift, find_peak
from shared.project_config import CONFIG
from shared.wording import counted, late_or_early
from vision.apple_vision import vision_is_available

LIPS = CONFIG["lips"]
SEARCH_SECONDS = 0.5
SPEECH_PADDING_SECONDS = 0.5
SHORTEST_WINDOW_SECONDS = 3
LONGEST_WINDOW_SECONDS = 8


@dataclass
class MouthAndVoice:
    mouth: np.ndarray
    voice: np.ndarray
    first_frame: int
    frame_rate: float
    speech: tuple


@dataclass
class WindowShift:
    start_seconds: float
    late_seconds: float
    match: float
    second_match: float

    @property
    def has_clear_peak(self):
        return not self.second_match > self.match / LIPS["second_peak_ratio"]

    def as_json(self):
        numbers = (self.start_seconds, self.late_seconds, self.match, self.second_match)
        return [None if np.isnan(number) else round(float(number), 3) for number in numbers]


@dataclass
class MouthAlignment:
    windows: list = field(default_factory=list)
    agreeing_windows: int = 0
    late_seconds: float | None = None
    moved_seconds: float | None = None
    whole_line_match: float | None = None
    reason: str = ""

    def keep_in_place(self, reason):
        self.moved_seconds = None
        self.reason = reason

    def as_json(self):
        return {
            "moved_s": self.moved_seconds,
            "late_s": self.late_seconds,
            "agreeing_windows": self.agreeing_windows,
            "whole_line_match": self.whole_line_match,
            "reason": self.reason or None,
            "windows": [window.as_json() for window in self.windows],
        }


def window_length(measured):
    first, end = measured.speech
    shortest, longest = [
        round(seconds * measured.frame_rate) for seconds in (SHORTEST_WINDOW_SECONDS, LONGEST_WINDOW_SECONDS)
    ]
    return int(np.clip((end - first) // 2, shortest, longest))


def window_starts(measured, length):
    first, end = measured.speech
    return range(first, end - length + 1, length // 2)


def mouth_is_visible(measured, start, length):
    return bool(np.isfinite(measured.mouth[start : start + length]).all())


def shortest_line_seconds():
    return SHORTEST_WINDOW_SECONDS * (LIPS["least_windows"] + 1) / 2 - 2 * SPEECH_PADDING_SECONDS


def measure_window(measured, start, length):
    in_window = np.full(len(measured.mouth), np.nan)
    in_window[start : start + length] = measured.mouth[start : start + length]
    search = round(SEARCH_SECONDS * measured.frame_rate)
    peak = find_peak(correlation_by_shift(in_window, measured.voice, search))
    start_seconds = (measured.first_frame + start) / measured.frame_rate
    return WindowShift(start_seconds, peak.shift / measured.frame_rate, peak.height, peak.second_height)


def measure_windows(measured, length):
    starts = window_starts(measured, length)
    return [measure_window(measured, start, length) for start in starts if mouth_is_visible(measured, start, length)]


def whole_line_match(measured, late_seconds):
    first, end = measured.speech
    frames = np.arange(len(measured.voice))
    voice = np.interp(frames + late_seconds * measured.frame_rate, frames, measured.voice, left=np.nan, right=np.nan)
    match = correlation(measured.mouth[first:end], voice[first:end])
    return round(match, 3) if np.isfinite(match) else None


def windows_near_median(windows, frame_seconds):
    middle = np.median([window.late_seconds for window in windows])
    tolerance = LIPS["agree_frames"] * frame_seconds + 1e-9
    return [window for window in windows if abs(window.late_seconds - middle) <= tolerance]


def best_match(windows):
    return max((window.match for window in windows if np.isfinite(window.match)), default=0)


def strong_windows(windows):
    return [window for window in windows if window.match >= LIPS["least_match"]]


def clear_windows(windows):
    return [window for window in strong_windows(windows) if window.has_clear_peak]


def reason_not_to_move(windows, frame_seconds):
    least = LIPS["least_windows"]
    strong, clear = strong_windows(windows), clear_windows(windows)
    if len(windows) < least:
        return f"the mouth is in view in {counted(len(windows), 'window')} of speech, {least} are needed"
    if len(strong) < least:
        return f"mouth and voice match too weakly, at best {best_match(windows):.2f}"
    if len(clear) < least:
        return "another shift matches almost as well"
    if len(windows_near_median(clear, frame_seconds)) < least:
        return "the windows disagree about the shift"
    return ""


def shift_to_mouth(measured, windows, frame_seconds):
    used = windows_near_median(clear_windows(windows), frame_seconds)
    late = round(float(np.median([window.late_seconds for window in used])), 4)
    match = whole_line_match(measured, late)
    alignment = MouthAlignment(windows, len(used), late, -late, match)
    if match is None or match < LIPS["least_match"]:
        alignment.keep_in_place(f"over the whole line mouth and voice match only {match or 0:.2f} at that shift")
    elif abs(late) > LIPS["largest_shift_s"]:
        largest = LIPS["largest_shift_s"]
        alignment.keep_in_place(f"the voice is {late_or_early(late)}, more than {largest:.2f} s")
    return alignment


def align_to_mouth(measured, frame_seconds):
    length = window_length(measured)
    if len(window_starts(measured, length)) < LIPS["least_windows"]:
        return MouthAlignment(reason=f"the line is shorter than {shortest_line_seconds():.0f} s of speech")
    windows = measure_windows(measured, length)
    reason = reason_not_to_move(windows, frame_seconds)
    if reason:
        return MouthAlignment(windows, reason=reason)
    return shift_to_mouth(measured, windows, frame_seconds)


def padded_speech_frames(film, line):
    start, end = line.audible_seconds
    first = max(0, round((start - SPEECH_PADDING_SECONDS) * film.fps))
    return first, min(film.frame_count, round((end + SPEECH_PADDING_SECONDS) * film.fps))


def measure_mouth_and_voice(film, line):
    speech_first, speech_end = padded_speech_frames(film, line)
    search = round(SEARCH_SECONDS * film.fps)
    first, end = max(0, speech_first - search), min(film.frame_count, speech_end + search)
    mouth = mouth_opening_on_screen(film, first, end)
    voice = speech_envelope(line.samples, film.fps, first, end)
    return MouthAndVoice(mouth, voice, first, film.fps, (speech_first - first, speech_end - first))


def align_line_to_mouth(film, line):
    if not line.audible_seconds:
        return MouthAlignment(reason="the line is silent")
    if not vision_is_available():
        return MouthAlignment(reason="the mouth is found with Apple Vision, which needs macOS and the Xcode tools")
    frame_seconds = 1 / part_with_line(film, line).frame_rate
    return align_to_mouth(measure_mouth_and_voice(film, line), frame_seconds)


def describe_mouth_alignment(name, alignment):
    if alignment.moved_seconds is None:
        return f"- Mouth, {name}: not moved, {alignment.reason}. **Watch the lips at normal speed**"
    moved = alignment.moved_seconds
    direction = "earlier" if moved < 0 else "later"
    windows = f"{alignment.agreeing_windows}/{len(alignment.windows)} windows agree"
    return f"- Mouth, {name}: moved {abs(moved) * 1000:.0f} ms {direction} to follow the mouth, {windows}"
