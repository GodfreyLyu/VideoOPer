import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

from shared.errors import Stop
from shared.project_config import CONFIG, PROJECT_FOLDER

REQUIRED_ITEMS = ("episode", "phase", "picture")


@dataclass
class PackConfig:
    file: Path
    episode: str
    phase: str
    picture: str
    opening_s: float = 0
    lines: list = field(default_factory=list)
    dialogue: str | None = None
    subtitles: str | None = None
    timeline: str | None = None
    source: str | None = None
    source_from_s: float = 0
    project_files: list = field(default_factory=list)

    @property
    def path_in_zip(self):
        if self.file.is_relative_to(PROJECT_FOLDER):
            return self.file.relative_to(PROJECT_FOLDER).as_posix()
        return f"{self.episode}/{self.phase}/edit/pack.json"


def file_in_project(name):
    path = (PROJECT_FOLDER / name).resolve()
    if not path.is_relative_to(PROJECT_FOLDER):
        raise Stop(f"{name} is not inside the project folder")
    return path


def check_items(items):
    unknown = set(items) - {item.name for item in fields(PackConfig) if item.name != "file"}
    if unknown:
        raise Stop("unknown item in the config: " + ", ".join(sorted(unknown)))
    for item in REQUIRED_ITEMS:
        if not items.get(item):
            raise Stop(f"the config has no {item}")


def check_names(config):
    if not re.fullmatch(CONFIG["episode_pattern"], config.episode):
        raise Stop(f"episode must match {CONFIG['episode_pattern']}, for example EP01")
    if not re.fullmatch(r"[\w-]+", config.phase):
        raise Stop("phase may only contain letters, digits, - and _, for example Phase6")


def check_dialogue_is_given(config):
    if not config.lines and not config.dialogue:
        raise Stop("at least one of lines and dialogue is needed")
    if not config.lines and not config.subtitles:
        raise Stop("without separate lines, subtitles is needed")


def read_pack_config(name):
    file = Path(name).resolve()
    try:
        items = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Stop(f"cannot read the config {name}: {error}") from error
    check_items(items)
    config = PackConfig(file=file, **{item: value for item, value in items.items() if value})
    check_names(config)
    check_dialogue_is_given(config)
    return config
