import shutil

from episode_pack.delivery_folder import OPENING, SILENT, SILENT_OPENING, WITH_SOUND
from episode_pack.video_encoding import DIALOGUE_SOUND, STANDARD_COLORS, WITHOUT_METADATA
from shared.ffmpeg import run_ffmpeg
from shared.video_colors import BT709_LABELS

PICTURE_ONLY = ("-map", "0:v:0")
PICTURE_AND_DIALOGUE = ("-map", "0:v:0", "-map", "1:a:0")


def export_silent_film(delivery):
    """Copies the approved picture. FFmpeg removes the sound if the picture has any."""
    silent = delivery.folder.video(SILENT)
    if not delivery.picture.has_sound:
        shutil.copyfile(delivery.picture.path, silent)
        return
    run_ffmpeg("-n", "-i", delivery.picture.path, *PICTURE_ONLY, "-c", "copy", *WITHOUT_METADATA, silent)


def export_film_with_sound(delivery):
    """Lets FFmpeg add the dialogue without encoding the picture again."""
    folder = delivery.folder
    inputs = ("-i", folder.video(SILENT), "-i", folder.sound("Dialogue"))
    run_ffmpeg("-n", *inputs, *PICTURE_AND_DIALOGUE, "-c:v", "copy", *DIALOGUE_SOUND, folder.video(WITH_SOUND))


def export_silent_opening(delivery):
    """Lets FFmpeg encode the first frames of the film as a file of their own."""
    folder = delivery.folder
    encoding = ("-vf", BT709_LABELS, "-c:v", "libx264", "-preset", "slow", "-crf", "12", *STANDARD_COLORS)
    frames = ("-frames:v", delivery.opening_frames)
    run_ffmpeg("-n", "-i", folder.video(SILENT), *PICTURE_ONLY, *frames, *encoding, folder.video(SILENT_OPENING))


def export_opening_with_sound(delivery):
    """Lets FFmpeg add the start of the dialogue to the opening."""
    folder = delivery.folder
    inputs = ("-i", folder.video(SILENT_OPENING), "-i", folder.sound("Dialogue"))
    length = ("-t", f"{delivery.opening_seconds:.6f}")
    run_ffmpeg("-n", *inputs, *PICTURE_AND_DIALOGUE, *length, "-c:v", "copy", *DIALOGUE_SOUND, folder.video(OPENING))


def export_film_versions(delivery):
    export_silent_film(delivery)
    export_film_with_sound(delivery)
    if delivery.opening_frames:
        export_silent_opening(delivery)
        export_opening_with_sound(delivery)
