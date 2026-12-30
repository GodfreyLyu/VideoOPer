from episode_pack.delivery_folder import COMPARISON, SILENT
from shared.errors import Stop


def record_markers(episode):
    return f"<!-- pack {episode} start -->", f"<!-- pack {episode} end -->"


def file_row(folder, name, sha256):
    path = folder.delivered_file(name)
    return f"| [{name}]({folder.path_from_base(path)}) | {path.stat().st_size} | `{sha256}` |"


def packing_record(folder, verification, person, time):
    start, end = record_markers(folder.episode)
    notes, results = folder.path_from_base(folder.notes), folder.path_from_base(folder.verification)
    lines = [
        start,
        f"## {folder.episode} {folder.phase} packing record",
        "",
        f"Written {time} by pack_episode.py, run by {person}. It only lists files. For approvals, "
        "running tasks and next steps, go by what the person or agent in charge has written.",
        "",
        f"Notes: [{notes}]({notes}). Verification: [verification.json]({results}). "
        f"{verification['files'][SILENT]['frames']} frames, dialogue at {verification['loudness_LUFS']} LUFS. "
        "Not uploaded.",
        "",
        "| File | Bytes | SHA-256 |",
        "| --- | --- | --- |",
        *(file_row(folder, name, sha256) for name, sha256 in verification["sha256"].items()),
        "",
        "- Verified: every video decodes completely, the picture equals the approved one, the versions with "
        "and without sound share the same picture, sound and picture are aligned, and the project zip "
        "rebuilds byte for byte and holds no source footage.",
        "- Not verified: " + ", ".join(verification["not_checked"]) + ".",
    ]
    if folder.video(COMPARISON).exists():
        lines.append("- The comparison shows source footage. Keep it private and do not upload it.")
    return "\n".join([*lines, end])


def place_packing_record(text, episode, record):
    start, end = record_markers(episode)
    if text.count(start) != text.count(end) or text.count(start) > 1:
        raise Stop("the packing markers in the handoff record are incomplete, tidy them by hand first")
    if start in text:
        before, _, rest = text.partition(start)
        return before + record + rest.partition(end)[2]
    before, heading, after = text.partition("\n## ")
    if heading:
        return f"{before}\n{record}\n\n## {after}"
    return f"{text.rstrip()}\n\n{record}\n"
