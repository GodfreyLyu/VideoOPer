import re
from pathlib import Path
from typing import NamedTuple

from shared.errors import Stop

TIME = r"(\d+):(\d+):(\d+)[,.](\d+)"
CUE = re.compile(rf"{TIME}\s*-->\s*{TIME}\n(.+)", re.S)


class Cue(NamedTuple):
    start: float
    end: float
    text: str


def to_seconds(hours, minutes, seconds, milliseconds):
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(milliseconds) / 1000


def parse_cue(block):
    found = CUE.search(block)
    if not found:
        raise Stop(f"wrong subtitle format: {block[:40]}")
    numbers = found.groups()
    return Cue(to_seconds(*numbers[:4]), to_seconds(*numbers[4:8]), numbers[8].strip())


def read_subtitles(path):
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r", "").strip()
    return [parse_cue(block) for block in re.split(r"\n\s*\n", text)]


def timecode(seconds):
    total = int(seconds) * 1000 + round(seconds % 1 * 1000)
    whole_seconds, milliseconds = divmod(total, 1000)
    minutes, second = divmod(whole_seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{second:02d},{milliseconds:03d}"


def subtitle_file_text(cues):
    return "\n".join(
        f"{number}\n{timecode(cue.start)} --> {timecode(cue.end)}\n{cue.text}\n" for number, cue in enumerate(cues, 1)
    )
