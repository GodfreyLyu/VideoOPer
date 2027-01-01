import argparse
from pathlib import Path

from shared.errors import Stop
from shared.ffmpeg import decode_and_count_frames, probe_media, read_frame_ticks
from shared.frame_numbers import parse_frame_range
from shared.project_config import path_in_project
from video_split.frame_lengths import describe_frame_lengths
from video_split.picture_files import write_pictures


def parse_arguments():
    parser = argparse.ArgumentParser(description="Write every frame of a video as a lossless picture")
    parser.add_argument("video", help="the video to split")
    parser.add_argument("folder", help="new or empty folder for the pictures")
    parser.add_argument("--frames", type=parse_frame_range, help="write only these frames, such as 129-278")
    return parser.parse_args()


def read_video(path):
    video = probe_media(path)["video"]
    if not video:
        raise Stop(f"{path} has no picture")
    return video


def require_clean_decoding(path):
    if not decode_and_count_frames(path, with_sound=False)[1]:
        raise Stop(
            f"the picture of {path.name} does not decode cleanly, so pictures would be missing or damaged. Use an undamaged copy"
        )


def require_free_folder(folder):
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise Stop(f"{folder} exists and is not an empty folder. Give a new folder")


def choose_frames(wanted, frame_count):
    if wanted is None:
        return range(frame_count)
    if wanted[-1] >= frame_count:
        raise Stop(f"the video has only the frames 0–{frame_count - 1}")
    return wanted


def run():
    options = parse_arguments()
    video_path, folder = Path(options.video).resolve(), Path(options.folder).resolve()
    video = read_video(video_path)
    require_free_folder(folder)
    require_clean_decoding(video_path)
    ticks = read_frame_ticks(video_path)
    frames = choose_frames(options.frames, len(ticks.times))
    width, height = write_pictures(video_path, video, frames, folder)
    print(f"{len(frames)} pictures of {width}x{height}, frames {frames[0]}–{frames[-1]}")
    print(describe_frame_lengths(ticks, frames))
    print("Folder: " + path_in_project(folder))
