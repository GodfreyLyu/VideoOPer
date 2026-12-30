import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from episode_pack.delivery_folder import DeliveryFolder
from episode_pack.project_files import is_working_file
from shared.errors import Stop
from shared.ffmpeg import ffmpeg_program
from shared.files import sha256_of
from shared.project_config import CONFIG_NAME, PROJECT_FOLDER, REPOSITORY, TOOLS_FOLDER

TOOLS_IN_ZIP = "videooper/tools"
SCRIPTS = ("pack_episode.py", "join_film.py", "match_colors.py")
PACKAGES = ("shared", "episode_pack", "film_join", "color_match", "vision")
SOURCE_SUFFIXES = (".py", ".swift")
REPOSITORY_FILES = ("LICENSE", "requirements.txt")
ALREADY_COMPRESSED = (".mp4", ".png", ".jpg", ".zip")


def find_tool_files():
    modules = [
        path
        for package in PACKAGES
        for path in sorted((TOOLS_FOLDER / package).iterdir())
        if path.suffix in SOURCE_SUFFIXES
    ]
    tools = [TOOLS_FOLDER / script for script in SCRIPTS] + modules
    files = {f"{TOOLS_IN_ZIP}/{path.relative_to(TOOLS_FOLDER).as_posix()}": path for path in tools}
    for name in REPOSITORY_FILES:
        if (REPOSITORY / name).is_file():
            files[f"videooper/{name}"] = REPOSITORY / name
    return files


def find_delivery_files(folder):
    found = [path for subfolder in ("audio", "edit") for path in sorted((folder.path / subfolder).rglob("*"))]
    return [path for path in found if is_working_file(path)] + [folder.notes]


def list_zip_contents(delivery):
    contents = {path.relative_to(PROJECT_FOLDER).as_posix(): path for path in delivery.project_files}
    contents |= {delivery.folder.path_from_base(path): path for path in find_delivery_files(delivery.folder)}
    contents |= find_tool_files()
    contents[CONFIG_NAME] = PROJECT_FOLDER / CONFIG_NAME
    contents[delivery.config.path_in_zip] = delivery.config.file
    return contents


def write_zip(file, contents):
    with zipfile.ZipFile(file, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, path in contents.items():
            is_compressed = path.suffix.lower() in ALREADY_COMPRESSED
            archive.write(path, name, zipfile.ZIP_STORED if is_compressed else zipfile.ZIP_DEFLATED)


def unpack_zip(file, folder):
    with zipfile.ZipFile(file) as archive:
        if archive.testzip():
            raise Stop("the project zip failed its integrity test")
        archive.extractall(folder)


def rebuild_from_zip(unpacked, config, rebuilt):
    """Runs the packing tool that is inside the zip as a separate Python process."""
    command = [sys.executable, "-B", f"{TOOLS_IN_ZIP}/pack_episode.py", config.path_in_zip]
    environment = {
        **os.environ,
        "FF": str(ffmpeg_program()),
        "PY": sys.executable,
        "VIDEOOPER_ROOT": str(unpacked),
    }
    process = subprocess.run(
        [*command, "--rebuild", str(rebuilt)],
        cwd=unpacked,
        env=environment,
        capture_output=True,
        text=True,
    )
    if process.returncode:
        raise Stop("rebuilding from the project zip failed: " + (process.stdout + process.stderr)[-500:])


def check_zip_rebuilds_delivery(delivery):
    folder = delivery.folder
    with tempfile.TemporaryDirectory(prefix="pack_") as temporary:
        unpacked, rebuilt = Path(temporary) / "unpacked", Path(temporary) / "rebuilt"
        unpack_zip(folder.project_zip, unpacked)
        rebuild_from_zip(unpacked, delivery.config, rebuilt)
        rebuilt_folder = DeliveryFolder(rebuilt, folder.episode, folder.phase)
        different = [
            version
            for version in delivery.rebuildable_versions
            if sha256_of(rebuilt_folder.video(version)) != sha256_of(folder.video(version))
        ]
    if different:
        raise Stop("the rebuild from the project zip differs: " + ", ".join(different))


def pack_project(delivery):
    contents = list_zip_contents(delivery)
    write_zip(delivery.folder.project_zip, contents)
    check_zip_rebuilds_delivery(delivery)
    return {
        "files": len(contents),
        "bytes": delivery.folder.project_zip.stat().st_size,
        "rebuild": "unpacked into an empty folder and rebuilt, "
        f"{len(delivery.rebuildable_versions)} videos identical byte for byte",
        "contains_source": False,
    }
