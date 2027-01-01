import copy
import json
import os
import sys
from pathlib import Path

from shared.errors import Stop

TOOLS_FOLDER = Path(__file__).resolve().parents[1]
REPOSITORY = TOOLS_FOLDER.parent
CONFIG_NAME = "videooper.json"
FREE_FORM_ITEMS = ("color_match.patches", "color_match.accent")
DEFAULTS = {
    "project": "",
    "size": [720, 1280],
    "fps": 60,
    "episode_pattern": r"[A-Za-z]+\d+",
    "font": None,
    "records": {"manifest": "manifest.json", "handoff": "Handoff.md", "archive": "archive"},
    "private": {
        "names": [r"\.mov$", r"raw_video", r"compare", r"old_new", r"_preview\."],
        "folders": ["source", "QC_*"],
    },
    "loudness_range": [-21, -14],
    "face": {
        "name": "Lead",
        "refs": [],
        "bank": None,
        "expect": "",
        "like": 0.93,
        "unlike": 0.90,
        "same_angle": 0.86,
        "mark": 2.8,
        "identity": {
            "detector": None,
            "recognizer": None,
            "same": 0.363,
            "least_score": 0.9,
            "smallest_face": 80,
            "drop": 0.15,
            "decline": 0.10,
        },
        "skin": {"smooth": 0.6, "rough": 1.6},
    },
    "qc": {
        "lag_s": 0.10,
        "position_px": [40, 60],
        "drift_px": 35,
        "scale": 0.20,
        "flash": 1.2,
        "jump": 2.6,
        "pop": 2.8,
        "lips_seen": 0.5,
        "lips_match": 0.5,
        "lips_lag_s": 0.10,
    },
    "versions": {"encoded_difference": 12},
    "follow": {"distance_px": 7, "predicted_px": 20},
    "outline": {"area_px": 45, "change": 110, "motion": 0.7},
    "lips": {
        "least_match": 0.3,
        "second_peak_ratio": 1.5,
        "least_windows": 3,
        "agree_frames": 2,
        "largest_shift_s": 0.25,
    },
    "color_match": {"patches": {}, "accent": None, "skin": 0.5, "brightness": 1.0},
}


def merge_config(defaults, changes, parent=""):
    merged = copy.deepcopy(defaults)
    for key, value in changes.items():
        if key not in defaults:
            raise Stop(f"unknown item in {CONFIG_NAME}: {parent}{key}")
        is_section = isinstance(defaults[key], dict) and parent + key not in FREE_FORM_ITEMS
        merged[key] = merge_config(defaults[key], value, f"{parent}{key}.") if is_section else value
    return merged


def existing_paths_in_command():
    names = [argument.partition("@")[0] for argument in sys.argv[1:] if argument and not argument.startswith("-")]
    return [Path(name).resolve() for name in names if Path(name).exists()]


def find_project_folder():
    if os.environ.get("VIDEOOPER_ROOT"):
        return Path(os.environ["VIDEOOPER_ROOT"]).resolve()
    for start in [*existing_paths_in_command(), Path.cwd()]:
        for folder in (start, *start.parents):
            if (folder / CONFIG_NAME).is_file():
                return folder
    return None


def read_config_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Stop(f"cannot read {path}: {error}") from error


def check_film_size(size):
    width, height = size
    if width % 4 or height % 4 or abs(width / height - 9 / 16) > 0.01:
        raise Stop(f"size must be 9:16 with both sides divisible by 4, such as [720, 1280] or [1080, 1920], not {size}")


def load_config(project_folder):
    path = project_folder / CONFIG_NAME if project_folder else None
    if not path or not path.is_file():
        return copy.deepcopy(DEFAULTS)
    config = merge_config(DEFAULTS, read_config_file(path))
    check_film_size(config["size"])
    return config


found_folder = find_project_folder()
PROJECT_FOLDER = found_folder or Path.cwd()
CONFIG = load_config(found_folder)


def require_project():
    if not (PROJECT_FOLDER / CONFIG_NAME).is_file():
        raise Stop(
            f"cannot find {CONFIG_NAME}. Create a project with create_project.py, or set the VIDEOOPER_ROOT variable"
        )


def path_in_project(path):
    path = Path(path).resolve()
    return path.relative_to(PROJECT_FOLDER).as_posix() if path.is_relative_to(PROJECT_FOLDER) else str(path)
