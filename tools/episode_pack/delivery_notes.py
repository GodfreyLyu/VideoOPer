from episode_pack.delivery_folder import WITH_SOUND
from episode_pack.project_zip import TOOLS_IN_ZIP
from episode_pack.verification import current_time
from shared.project_config import CONFIG
from shared.wording import counted


def introduction(delivery):
    folder = delivery.folder
    return [
        f"# {folder.episode} {folder.phase} delivery notes",
        "",
        f"Made on {current_time()[:10]} by `pack_episode.py` from VideoOPer. "
        f"Write the summary of the episode in `{folder.episode}/README.md`.",
        "",
    ]


def files_for_editing(delivery, verification):
    prefix, picture = delivery.folder.file_prefix, delivery.picture
    width, height = CONFIG["size"]
    lines = [
        "## For editing",
        "",
        "| File | Content |",
        "| --- | --- |",
        f"| `outputs/{prefix}{WITH_SOUND}.mp4` | With sound, dialogue only, {picture.seconds:.2f} s, "
        f"{width}×{height}, {picture.frame_rate:g} fps, dialogue at {verification['loudness_LUFS']} LUFS |",
        f"| `outputs/{prefix}Clean.mp4` | Silent, exactly the same picture |",
    ]
    if delivery.opening_frames:
        lines.append(
            f"| `outputs/{prefix}Opening.mp4`, `{prefix}Opening_Clean.mp4` | "
            f"The {delivery.opening_seconds:.2f} s opening on its own, with sound and silent |"
        )
    tracks = delivery.dialogue.tracks
    single_tracks = f" and {counted(len(tracks), 'single track')}" if tracks else ""
    return [
        *lines,
        f"| `audio/` | Dialogue mix{single_tracks}, as long as the film, aligned from second 0 |",
        "| `edit/Dialogue.srt`, `edit/Timeline.csv` | Subtitles (not burned in) and timeline |",
        "",
        "Do not layer the version with sound and the dialogue tracks on top of each other.",
        "",
    ]


def describe_comparison(delivery):
    text = (
        f"- `outputs/{delivery.folder.file_prefix}Compare.mp4`: source on the left, film on the right, silent. "
        "It shows source footage, so do not publish or upload it."
    )
    missing = delivery.source.missing_seconds
    if missing > 0.1:
        text += f" The source is {missing:.1f} s shorter than the main part and holds its last frame after that."
    return text


def private_files(delivery):
    return [
        "## Private",
        "",
        *([describe_comparison(delivery)] if delivery.source else []),
        f"- `outputs/{delivery.folder.file_prefix}Project.zip`: everything for a rebuild, "
        "without source footage or comparison.",
        "",
    ]


def dialogue_table(cues):
    return [
        "## Dialogue",
        "",
        "| Film time | Line |",
        "| --- | --- |",
        *(f"| {cue.start:.2f}–{cue.end:.2f} s | {cue.text} |" for cue in cues),
        "",
    ]


def rebuild_instructions(config):
    return [
        "## Rebuild from the project zip",
        "",
        "Unpack it into an empty folder and run this at the top level. "
        "It needs a Python with numpy and an FFmpeg with libx264:",
        "",
        f"`FF=<ffmpeg> PY=<python3> python3 {TOOLS_IN_ZIP}/pack_episode.py {config.path_in_zip} --rebuild new_folder`",
        "",
        "This rebuilds the delivered files from the approved picture. "
        "To make the picture itself again, see the notes of each phase in the zip.",
        "",
        "## Not checked",
        "",
        "Listening by ear, watching at normal speed, playback on a phone or in an editor. "
        "All other results are in `logs/verification.json`.",
        "",
    ]


def write_delivery_notes(delivery, verification):
    if delivery.folder.notes.exists():
        return
    lines = [
        *introduction(delivery),
        *files_for_editing(delivery, verification),
        *private_files(delivery),
        *dialogue_table(delivery.dialogue.cues),
        *rebuild_instructions(delivery.config),
    ]
    delivery.folder.notes.write_text("\n".join(lines), encoding="utf-8")
