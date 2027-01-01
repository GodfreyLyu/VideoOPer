from shared.errors import Stop
from shared.frame_numbers import require_numbers
from shared.numbered_pictures import PictureFolder
from shared.picture_size import describe_size, picture_size


def open_film_pictures(folder):
    if not folder.is_dir():
        raise Stop(f"{folder} is not a folder of pictures")
    return PictureFolder(folder)


def film_frame_numbers(pictures, wanted):
    if wanted is None:
        wanted = range(pictures.numbers[0], pictures.numbers[-1] + 1)
    require_numbers(pictures.path, pictures.numbers, wanted)
    return list(wanted)


def film_size(pictures, number):
    size = picture_size(next(pictures.pictures([number])))
    if size[0] % 2 or size[1] % 2:
        raise Stop(f"both sides of the pictures must be even for H.264, not {describe_size(size)}")
    return size
