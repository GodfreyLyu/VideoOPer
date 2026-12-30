import json
import os
import shutil
import time
from contextlib import contextmanager

from episode_pack.handoff_update import packing_record, place_packing_record
from episode_pack.manifest_update import update_manifest
from episode_pack.verification import current_time
from shared.errors import Stop
from shared.files import sha256_of
from shared.project_config import CONFIG, PROJECT_FOLDER

MANIFEST, HANDOFF = CONFIG["records"]["manifest"], CONFIG["records"]["handoff"]
RECENT_SECONDS = 180


def copy_records_for_test(base):
    long_ago = time.time() - 999
    for name in (MANIFEST, HANDOFF):
        shutil.copyfile(PROJECT_FOLDER / name, base / name)
        os.utime(base / name, (long_ago, long_ago))


def check_nobody_is_writing(base, ignore_recent_changes):
    for name in (MANIFEST, HANDOFF):
        path = base / name
        if not path.is_file():
            raise Stop(f"cannot find {path}")
        age = time.time() - path.stat().st_mtime
        if age < RECENT_SECONDS and not ignore_recent_changes:
            raise Stop(
                f"{name} changed {age:.0f} s ago, so another task may be writing to it. The delivered files "
                "are ready. Once nobody is writing, add the records with --register-only"
            )


@contextmanager
def records_lock(base):
    lock = base / ".pack_register.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise Stop(f"another run is writing the records. If that is not the case, delete {lock}") from error
    try:
        yield
    finally:
        lock.unlink()


def read_verification(folder):
    verification = json.loads(folder.verification.read_text(encoding="utf-8"))
    for name, sha256 in verification["sha256"].items():
        if sha256_of(folder.delivered_file(name)) != sha256:
            raise Stop(f"{name} changed since it was verified and will not be registered")
    return verification


def archive_records(folder, contents, time_of_change):
    archive = folder.base / CONFIG["records"]["archive"]
    archive.mkdir(parents=True, exist_ok=True)
    stamp = time_of_change[:19].replace("-", "").replace(":", "").replace("T", "_")
    for path, content in contents.items():
        copy = archive / f"{path.stem}_pre_{folder.episode}_{folder.phase}_{stamp}{path.suffix}"
        with open(copy, "xb") as file:
            file.write(content)


def replace_records(contents, new_texts):
    temporary_files = {path: path.with_name(path.name + ".pack.tmp") for path in new_texts}
    for path, text in new_texts.items():
        temporary_files[path].write_text(text, encoding="utf-8")
    if any(path.read_bytes() != content for path, content in contents.items()):
        for file in temporary_files.values():
            file.unlink()
        raise Stop(
            "someone changed the shared records just before writing, so nothing was written. "
            "Try again with --register-only"
        )
    for path, file in temporary_files.items():
        os.replace(file, path)


def update_records(folder, config, person):
    manifest_file, handoff_file = folder.base / MANIFEST, folder.base / HANDOFF
    contents = {path: path.read_bytes() for path in (manifest_file, handoff_file)}
    manifest = json.loads(contents[manifest_file])
    verification = read_verification(folder)
    now = current_time()
    update_manifest(manifest, folder, config, verification, person, now)
    record = packing_record(folder, verification, person, now)
    new_texts = {
        manifest_file: json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        handoff_file: place_packing_record(contents[handoff_file].decode("utf-8"), folder.episode, record),
    }
    archive_records(folder, contents, now)
    replace_records(contents, new_texts)


def register_delivery(folder, config, person, ignore_recent_changes):
    check_nobody_is_writing(folder.base, ignore_recent_changes)
    with records_lock(folder.base):
        update_records(folder, config, person)
