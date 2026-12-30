import fnmatch
import glob
import re
from pathlib import Path

from episode_pack.pack_config import file_in_project
from shared.errors import Stop
from shared.files import sha256_of
from shared.project_config import CONFIG, CONFIG_NAME, PROJECT_FOLDER


def is_working_file(path):
    return path.is_file() and not path.name.startswith(".") and "__pycache__" not in str(path)


def find_matching_files(pattern):
    if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise Stop(f"{pattern} must be a relative path inside the project")
    found = map(Path, sorted(glob.glob(str(PROJECT_FOLDER / pattern), recursive=True)))
    files = [path for path in found if is_working_file(path)]
    if not files:
        raise Stop(f"nothing matches {pattern} in project_files")
    return files


def has_private_name(path):
    return any(re.search(pattern, path.name, re.IGNORECASE) for pattern in CONFIG["private"]["names"])


def is_in_private_folder(path):
    folders = path.relative_to(PROJECT_FOLDER).parts[:-1]
    return any(fnmatch.fnmatch(folder, pattern) for folder in folders for pattern in CONFIG["private"]["folders"])


def is_copy_of(path, source):
    if not source or path.stat().st_size != source.path.stat().st_size:
        return False
    return sha256_of(path) == sha256_of(source.path)


def refuse_private_files(files, source):
    for path in files:
        if has_private_name(path) or is_in_private_folder(path) or is_copy_of(path, source):
            raise Stop(
                f"{path.relative_to(PROJECT_FOLDER)} looks like source footage, a piece of it or a comparison "
                "that shows it, and may not go into the project zip. If that is wrong, change private in "
                f"{CONFIG_NAME}"
            )


def collect_project_files(config, picture, source):
    matching = [path for pattern in config.project_files for path in find_matching_files(pattern)]
    recordings = [file_in_project(line["file"]) for line in config.lines]
    single_files = [file_in_project(name) for name in (config.dialogue, config.subtitles, config.timeline) if name]
    files = list(dict.fromkeys([picture.path, *recordings, *single_files, *matching]))
    refuse_private_files(files, source)
    return files
