import numpy as np

from shared.project_config import path_in_project


def rounded(values):
    return [None if not np.isfinite(value) else round(float(value), 2) for value in np.ravel(values)]


def describe_part(motion, gap):
    return {
        "name": gap.name,
        "film_box": motion.part.film_box,
        "source_box": motion.part.source_box,
        "limit": gap.limit,
        "usual_offset": rounded(motion.usual_offset),
        "source_x": rounded(motion.source_shifts[:, 0]),
        "source_y": rounded(motion.source_shifts[:, 1]),
        "film_x": rounded(motion.film_shifts[:, 0]),
        "film_y": rounded(motion.film_shifts[:, 1]),
        "distance": rounded(gap.distances),
    }


def describe_pair(gap):
    return {"name": gap.name, "limit": gap.limit, "distance": rounded(gap.distances)}


def describe_result(source_path, film_path, follow, reference, sheet_frames):
    return {
        "source": path_in_project(source_path),
        "film": path_in_project(film_path),
        "reference": reference,
        "sheet_frames": sheet_frames,
        "frames": follow.numbers,
        "parts": [describe_part(*part) for part in zip(follow.motions, follow.parts, strict=True)],
        "pairs": [describe_pair(gap) for gap in follow.pairs],
    }
