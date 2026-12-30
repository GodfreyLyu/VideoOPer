from dataclasses import dataclass
from pathlib import Path

from episode_pack.delivery_folder import (
    COMPARISON,
    OPENING,
    SILENT,
    SILENT_OPENING,
    WITH_SOUND,
    DeliveryFolder,
)
from episode_pack.dialogue_tracks import Dialogue
from episode_pack.pack_config import PackConfig


@dataclass
class Picture:
    path: Path
    frame_rate: float
    frame_count: int
    has_sound: bool
    video: dict

    @property
    def seconds(self):
        return self.frame_count / self.frame_rate


@dataclass
class Source:
    path: Path
    start_seconds: float
    missing_seconds: float
    video: dict


@dataclass
class Delivery:
    config: PackConfig
    folder: DeliveryFolder
    picture: Picture
    opening_frames: int
    dialogue: Dialogue
    source: Source | None
    project_files: list

    @property
    def opening_seconds(self):
        return self.opening_frames / self.picture.frame_rate

    @property
    def rebuildable_versions(self):
        return [SILENT, WITH_SOUND, *([SILENT_OPENING, OPENING] if self.opening_frames else [])]

    @property
    def versions(self):
        return [*self.rebuildable_versions, *([COMPARISON] if self.source else [])]
