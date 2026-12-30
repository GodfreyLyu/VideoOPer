from dataclasses import dataclass

import numpy as np

from shared.ffmpeg import probe_media, run_ffmpeg
from shared.project_config import PROJECT_FOLDER
from shared.sound import FULL_SCALE, SAMPLE_RATE

STEPS_PER_SECOND = 200
SEARCH_STEPS = 60
READABLE_MATCH = 0.88
LEAST_VARIATION = 0.05
NOTICEABLE_LAG = 0.06


@dataclass
class LipSync:
    match: float
    readable_windows: int
    windows: int
    late_seconds: float | None
    late_by_time: list

    def as_json(self):
        return {
            "match": self.match,
            "readable": f"{self.readable_windows}/{self.windows}",
            "late_s": self.late_seconds,
            "parts": [list(entry) for entry in self.late_by_time],
        }


def read_clip_sound(path, start_seconds):
    """Lets FFmpeg decode the sound that came with the clip to one channel."""
    decode = ("-map", "0:a:0", "-ac", 1, "-ar", SAMPLE_RATE, "-f", "f32le", "-")
    return np.frombuffer(run_ffmpeg("-i", path, *decode), np.float32)[round(start_seconds * SAMPLE_RATE) :]


def loudness_curve(samples):
    step = SAMPLE_RATE // STEPS_PER_SECOND
    blocks = samples[: len(samples) // step * step].reshape(-1, step)
    loudness = np.log(np.sqrt((blocks**2).mean(1)) + 3e-3)
    return np.convolve(loudness, np.ones(5) / 5, "same")


def find_lag(line_curve, clip_curve, start, end):
    first, last = max(0, int(start * STEPS_PER_SECOND)), min(len(line_curve), int(end * STEPS_PER_SECOND))
    line_window = line_curve[first:last]
    best = (0, 0)
    for step in range(-SEARCH_STEPS, SEARCH_STEPS + 1):
        if first + step < 0 or last + step > len(clip_curve):
            continue
        clip_window = clip_curve[first + step : last + step]
        if line_window.std() > LEAST_VARIATION and clip_window.std() > LEAST_VARIATION:
            match = float(np.corrcoef(line_window, clip_window)[0, 1])
            best = max(best, (match, -step / STEPS_PER_SECOND))
    return best


def part_with_line(film, line):
    start, _ = line.audible_seconds
    return next(part for part in film.parts if part.end_frame / film.fps > start)


def original_clip(part, line):
    return PROJECT_FOLDER / line.lips if isinstance(line.lips, str) else part.path


def measure_lip_sync(line_curve, clip_curve, start, end, part_start):
    window_starts = np.arange(start - 0.1, max(start, end - 0.35), 0.2)
    windows = [(at, *find_lag(line_curve, clip_curve, at, at + 0.5)) for at in window_starts]
    readable = [(at, lag) for at, match, lag in windows if match >= READABLE_MATCH]
    overall_match, _ = find_lag(line_curve, clip_curve, start - 0.15, end + 0.15)
    return LipSync(
        match=round(overall_match, 2),
        readable_windows=len(readable),
        windows=len(windows),
        late_seconds=round(float(np.median([lag for _, lag in readable])), 3) if readable else None,
        late_by_time=[(round(part_start + at + 0.25, 2), round(lag, 3)) for at, lag in readable],
    )


def compare_with_clip_sound(film, line):
    part = part_with_line(film, line)
    clip = original_clip(part, line)
    if part.source or not probe_media(clip)["sound_streams"]:
        return None
    part_start, part_end = part.first_frame / film.fps, part.end_frame / film.fps
    clip_start = round(part.clip_start * part.frame_rate) / part.frame_rate
    clip_sound = read_clip_sound(clip, clip_start)
    line_sound = line.samples[round(part_start * SAMPLE_RATE) : round(part_end * SAMPLE_RATE)] / FULL_SCALE
    shared_length = min(len(clip_sound), len(line_sound))
    clip_curve = loudness_curve(clip_sound[:shared_length])
    line_curve = loudness_curve(line_sound[:shared_length])
    start, end = [seconds - part_start for seconds in line.audible_seconds]
    return measure_lip_sync(line_curve, clip_curve, start, min(end, shared_length / SAMPLE_RATE), part_start)


def describe_lag(seconds):
    return f"{abs(seconds):.2f} s {'late' if seconds > 0 else 'early'}"


def describe_overall_lag(seconds):
    if abs(seconds) <= NOTICEABLE_LAG:
        return f"in sync ({abs(seconds):.2f} s off)"
    return f"**{describe_lag(seconds)}**"


def describe_lip_sync(name, sync):
    if sync is None:
        return f"- Lips, {name}: the clip has no sound of its own to compare. Give the original clip in lips"
    if sync.late_seconds is None:
        return f"- Lips, {name}: does not match the sound of the clip. **Watch the lips at normal speed**"
    exceptions = [f"{describe_lag(lag)} near {at:.2f} s" for at, lag in sync.late_by_time if abs(lag) > NOTICEABLE_LAG]
    text = f"- Lips, {name}: against the sound of the clip, {describe_overall_lag(sync.late_seconds)} overall"
    text += ", with " + ", ".join(exceptions) if exceptions else ""
    return f"{text}. {sync.readable_windows}/{sync.windows} windows readable"
