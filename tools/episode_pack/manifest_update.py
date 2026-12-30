from episode_pack.delivery_folder import COMPARISON, OPENING, SILENT, SILENT_OPENING, WITH_SOUND
from shared.files import sha256_of

ROLES = {"outputs": "delivery", "audio": "voice", "edit": "script or timeline", "logs": "log"}


def describe_file(folder, path):
    subfolder = path.relative_to(folder.path).parts[0]
    return {
        "path": folder.path_from_base(path),
        "sources": [],
        "episode": folder.episode,
        "role": ROLES.get(subfolder, "notes"),
        "version_or_phase": folder.phase,
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
    }


def is_hidden(path, folder):
    return any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(folder.base).parts)


def replace_file_records(manifest, folder):
    paths = [path for path in sorted(folder.path.rglob("*")) if path.is_file() and not is_hidden(path, folder)]
    records = [describe_file(folder, path) for path in paths]
    replaced = {record["path"] for record in records}
    manifest["files"] = [record for record in manifest["files"] if record["path"] not in replaced] + records


def update_totals(manifest):
    files = manifest["files"]
    unique_sizes = {record["sha256"]: record["bytes"] for record in files}
    manifest["source_file_count"] = len(files)
    manifest["source_bytes"] = sum(record["bytes"] for record in files)
    manifest["unique_content_count"] = len(unique_sizes)
    manifest["unique_content_bytes"] = sum(unique_sizes.values())


def find_key_files(folder, config):
    files = {
        "latest_master": folder.video(WITH_SOUND),
        "latest_silent_edit": folder.video(SILENT),
        "editable_package": folder.project_zip,
        "dialogue": folder.sound("Dialogue"),
        "latest_notes": folder.notes,
    }
    if folder.video(OPENING).exists():
        files |= {"opening": folder.video(OPENING), "opening_silent": folder.video(SILENT_OPENING)}
    if folder.video(COMPARISON).exists():
        files["compare"] = folder.video(COMPARISON)
    key_files = {f"{folder.episode}_{name}": folder.path_from_base(path) for name, path in files.items()}
    if config.source:
        key_files[f"{folder.episode}_original_video"] = config.source
    return key_files


def update_key_files(manifest, key_files):
    current = manifest["key_files"]
    replaced = {name: current[name] for name, path in key_files.items() if current.get(name) not in (None, path)}
    current.update(key_files)
    return replaced


def record_check(manifest, folder, verification, person, time, replaced_key_files):
    check = {
        "status": "local_verified_packaged",
        "packaged_at": time,
        "packaged_by": person,
        "frames": verification["files"][SILENT]["frames"],
        "zip_rebuild": "byte_identical",
        "cloud_sync": "not_uploaded",
        "not_checked": verification["not_checked"],
    }
    if replaced_key_files:
        check["replaced_key_files"] = replaced_key_files
    manifest["checks"][f"{folder.episode}_{folder.phase}"] = check


def record_episode_status(manifest, folder, time):
    with_sound = folder.path_from_base(folder.video(WITH_SOUND))
    news = f"{folder.phase} is packed and verified locally, version with sound: {with_sound}."
    status = manifest["episode_status"].get(folder.episode, "")
    if news not in status:
        status = f"{status} {time[:10]} {news}".strip()
    manifest["episode_status"][folder.episode] = status


def update_manifest(manifest, folder, config, verification, person, time):
    manifest.setdefault("files", [])
    for section in ("key_files", "checks", "episode_status"):
        manifest.setdefault(section, {})
    replace_file_records(manifest, folder)
    update_totals(manifest)
    replaced_key_files = update_key_files(manifest, find_key_files(folder, config))
    record_check(manifest, folder, verification, person, time, replaced_key_files)
    record_episode_status(manifest, folder, time)
    manifest["updated_at"] = time
