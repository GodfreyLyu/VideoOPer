import tempfile
from dataclasses import replace
from pathlib import Path

from shared.errors import Stop
from shared.picture_size import pictures_of_one_size
from silent_export.film_check import check_film
from silent_export.film_pictures import film_size
from silent_export.h264_encoding import encode_film


def keep_film(unfinished, film):
    if film.exists():
        raise Stop(f"{film} appeared during the export and is not overwritten")
    unfinished.rename(film)


def export_film(film, pictures, numbers, times, rule):
    size = film_size(pictures, numbers[0])
    film.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".unfinished_", dir=film.parent) as temporary:
        unfinished = Path(temporary) / film.name
        encode_film(unfinished, size, pictures_of_one_size(pictures, numbers, size), times)
        result = check_film(unfinished, pictures, numbers, times, rule)
        if not result.problems:
            keep_film(unfinished, film)
    return replace(result, film=film)
