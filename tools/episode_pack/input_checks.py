from episode_pack.delivery import Delivery, Picture, Source
from episode_pack.dialogue_tracks import load_dialogue
from episode_pack.pack_config import file_in_project
from episode_pack.project_files import collect_project_files
from shared.errors import Stop
from shared.ffmpeg import decode_and_count_frames, has_rotation_flag, probe_media
from shared.project_config import CONFIG

BT709_OR_UNTAGGED = {"matrix": ("bt709", None), "range": ("tv", None)}


def refuse_rotation_flag(path):
    if has_rotation_flag(path):
        raise Stop(
            f"{path.name} has a rotation flag that turns or mirrors the picture, and some players ignore it. "
            "Export the picture again without the flag"
        )


def check_picture_format(media):
    video = media["video"]
    width, height = CONFIG["size"]
    if video["codec"] != "h264" or video["size"] != CONFIG["size"] or video["pix"] != "yuv420p":
        raise Stop(f"the final picture must be {width}x{height} H.264 yuv420p, not {video}")
    if media["duration"] is None or not video["fps"]:
        raise Stop("cannot read the duration or frame rate of the picture")
    check_picture_colors(video["colors"])


def check_picture_colors(colors):
    if any(colors[tag] not in allowed for tag, allowed in BT709_OR_UNTAGGED.items()):
        found = f"{colors['matrix'] or 'untagged'} with {colors['range'] or 'untagged'} range"
        raise Stop(f"the final picture must have BT.709 colors with limited range, not {found}")


def load_picture(config):
    path = file_in_project(config.picture)
    media = probe_media(path)
    if not media["video"]:
        raise Stop(f"{path.name} has no picture")
    refuse_rotation_flag(path)
    check_picture_format(media)
    frames, decodes_cleanly = decode_and_count_frames(path)
    if not frames:
        raise Stop(f"{path.name} has no picture")
    picture = Picture(path, media["video"]["fps"], frames, bool(media["sound_streams"]), media["video"])
    if abs(picture.seconds - media["duration"]) > 1.5 / picture.frame_rate:
        raise Stop(
            f"the frame rate is uneven: {picture.frame_count} frames at {picture.frame_rate:g} fps, "
            f"but {media['duration']} s long"
        )
    if not decodes_cleanly:
        raise Stop("the final picture has decoding errors")
    return picture


def count_opening_frames(config, picture):
    frames = round(config.opening_s * picture.frame_rate)
    if not 0 <= frames < picture.frame_count:
        raise Stop("opening_s is longer than the film")
    return frames


def load_source(config, picture, opening_frames):
    path = file_in_project(config.source)
    media = probe_media(path)
    if not media["video"]:
        raise Stop("the source has no picture")
    start = float(config.source_from_s)
    main_seconds = (picture.frame_count - opening_frames) / picture.frame_rate
    return Source(path, start, max(0, main_seconds - (media["duration"] - start)), media["video"])


def check_inputs(config, folder, is_rebuild):
    picture = load_picture(config)
    opening_frames = count_opening_frames(config, picture)
    dialogue = load_dialogue(config, picture)
    source = load_source(config, picture, opening_frames) if config.source and not is_rebuild else None
    project_files = [] if is_rebuild else collect_project_files(config, picture, source)
    folder.check_nothing_is_delivered_yet()
    return Delivery(config, folder, picture, opening_frames, dialogue, source, project_files)
