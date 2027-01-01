from dataclasses import asdict

import numpy as np

from body_follow.finding import choose_verdict
from shared.project_config import path_in_project


def rounded(values):
    return [None if not np.isfinite(value) else round(float(value), 2) for value in np.ravel(values)]


def describe_gap(gap):
    return {
        "name": gap.name,
        "limit": gap.limit,
        "distance": rounded(gap.distances),
        "uncertainty": rounded(gap.uncertainty),
        "right": rounded(gap.deviations[:, 0]),
        "down": rounded(gap.deviations[:, 1]),
    }


def describe_part(motion):
    return {
        **describe_gap(motion.gap),
        "film_box": motion.part.film_box,
        "source_box": motion.part.source_box,
        "source_x": rounded(motion.source_shifts[:, 0]),
        "source_y": rounded(motion.source_shifts[:, 1]),
        "film_x": rounded(motion.film_shifts[:, 0]),
        "film_y": rounded(motion.film_shifts[:, 1]),
    }


def describe_finding(found, seconds):
    numbers = {name: round(value, 2) if isinstance(value, float) else value for name, value in asdict(found).items()}
    times = {"first_second": seconds.get(found.first_frame), "last_second": seconds.get(found.last_frame)}
    return numbers | times


def describe_result(source_path, film_path, follow, findings, reference, sheet_frames, seconds):
    return {
        "verdict": choose_verdict(findings),
        "findings": [describe_finding(found, seconds) for found in findings],
        "source": path_in_project(source_path),
        "film": path_in_project(film_path),
        "reference": reference,
        "sheet_frames": sheet_frames,
        "frames": follow.numbers,
        "parts": [describe_part(motion) for motion in follow.motions],
        "pairs": [describe_gap(pair) for pair in follow.pairs],
    }
