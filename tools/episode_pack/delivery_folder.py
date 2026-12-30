from dataclasses import dataclass
from pathlib import Path

from shared.errors import Stop
from shared.project_config import CONFIG

WITH_SOUND = f"{min(CONFIG['size'])}p"
SILENT = "Clean"
OPENING = "Opening"
SILENT_OPENING = "Opening_Clean"
COMPARISON = "Compare"
SUBFOLDERS = ("outputs", "audio", "edit", "logs")


@dataclass(frozen=True)
class DeliveryFolder:
    base: Path
    episode: str
    phase: str

    @property
    def path(self):
        return self.base / self.episode / self.phase

    @property
    def file_prefix(self):
        return f"{self.episode}_{self.phase}_"

    @property
    def project_zip(self):
        return self.path / "outputs" / f"{self.file_prefix}Project.zip"

    @property
    def subtitles(self):
        return self.path / "edit/Dialogue.srt"

    @property
    def timeline(self):
        return self.path / "edit/Timeline.csv"

    @property
    def notes(self):
        return self.path / "README.md"

    @property
    def verification(self):
        return self.path / "logs/verification.json"

    def video(self, version):
        return self.path / "outputs" / f"{self.file_prefix}{version}.mp4"

    def sound(self, name):
        return self.path / "audio" / f"{self.file_prefix}{name}.wav"

    def delivered_file(self, name):
        return self.path / ("audio" if name.endswith(".wav") else "outputs") / name

    def delivered_files(self):
        files = [file for subfolder in ("outputs", "audio") for file in sorted((self.path / subfolder).iterdir())]
        return [file for file in files if file.name.startswith(self.file_prefix)]

    def path_from_base(self, file):
        return file.relative_to(self.base).as_posix()

    def create(self):
        for subfolder in SUBFOLDERS:
            (self.path / subfolder).mkdir(parents=True, exist_ok=True)

    def check_nothing_is_delivered_yet(self):
        existing = [
            file
            for subfolder in ("outputs", "audio", "logs")
            for file in (self.path / subfolder).glob(self.file_prefix + "*")
        ]
        if self.verification.exists():
            existing.append(self.verification)
        if existing:
            raise Stop(f"{existing[0]} already exists and will not be overwritten. Use another phase name")
