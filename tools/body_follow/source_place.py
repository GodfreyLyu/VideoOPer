from shared.errors import Stop
from shared.picture_place import PicturePlace

LARGEST_HEIGHT_MISMATCH = 0.01


def fill_film(source_size, film_size):
    (source_width, source_height), (film_width, film_height) = source_size, film_size
    height = source_height * film_width / source_width
    if abs(height - film_height) > LARGEST_HEIGHT_MISMATCH * film_height:
        raise Stop(
            f"the source is {source_width}x{source_height} and the film {film_width}x{film_height}. "
            "Say where the source sits in the film with --source-at left,top,width"
        )
    return PicturePlace(0, 0, film_width)
