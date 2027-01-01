from shared.errors import Stop
from shared.numbered_pictures import PictureFolder
from shared.video_pictures import VideoPictures


def open_pictures(path, first_frame):
    if not path.exists():
        raise Stop(f"cannot find {path}")
    return PictureFolder(path) if path.is_dir() else VideoPictures(path, first_frame)
