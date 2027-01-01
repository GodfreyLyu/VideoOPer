from shared.errors import Stop
from shared.frame_numbers import require_numbers
from shared.numbered_pictures import PictureFolder


def open_film_pictures(folder):
    if not folder.is_dir():
        raise Stop(f"{folder} is not a folder of pictures")
    return PictureFolder(folder)


def film_frame_numbers(pictures, wanted):
    if wanted is None:
        wanted = range(pictures.numbers[0], pictures.numbers[-1] + 1)
    require_numbers(pictures.path, pictures.numbers, wanted)
    return list(wanted)


def picture_size(picture):
    return picture.shape[1], picture.shape[0]


def film_size(pictures, number):
    width, height = picture_size(next(pictures.pictures([number])))
    if width % 2 or height % 2:
        raise Stop(f"both sides of the pictures must be even for H.264, not {width}x{height}")
    return width, height


def pictures_of_one_size(pictures, numbers, size):
    for number, picture in zip(numbers, pictures.pictures(numbers), strict=True):
        if picture_size(picture) != size:
            width, height = picture_size(picture)
            raise Stop(f"picture {number} is {width}x{height}, the first one is {size[0]}x{size[1]}")
        yield picture
