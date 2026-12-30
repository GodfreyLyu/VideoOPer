import numpy as np

from clip_check.clip_frames import HEAD_AND_SHOULDERS
from shared.project_config import CONFIG

SUSPECT_SCALE = CONFIG["qc"]["scale"]
FAR_OFF = 150
SHARE_FAR_OFF = 0.3
FEWEST_JOINTS = 5
FEWEST_MOMENTS = 5


def spread_around_center(points):
    return ((points - points.mean(0)) ** 2).sum()


def scale_between(source_points, clip_points):
    in_both = ~np.isnan(source_points[:, 0] + clip_points[:, 0])
    if in_both.sum() < FEWEST_JOINTS:
        return np.nan
    return np.sqrt(spread_around_center(clip_points[in_both]) / spread_around_center(source_points[in_both]))


def compare_person_size(times, source_joints, clip_joints, duration, suspects):
    head_offsets = np.nanmedian((clip_joints - source_joints)[:, HEAD_AND_SHOULDERS], 1)
    scales = np.array([scale_between(old, new) for old, new in zip(source_joints, clip_joints, strict=True)])
    result = {"head_offset_px": np.nan_to_num(np.nanmedian(head_offsets, 0)).round().tolist()}
    if (~np.isnan(scales)).sum() > FEWEST_MOMENTS:
        result["person_scale"] = round(float(np.nanmedian(scales)), 2)
    distances = np.hypot(*head_offsets.T)
    known_distances = np.nan_to_num(distances)
    is_far_off = (known_distances > FAR_OFF).mean() > SHARE_FAR_OFF
    if is_far_off or abs(result.get("person_scale", 1) - 1) > SUSPECT_SCALE:
        suspects.add(
            0,
            duration,
            times[int(known_distances.argmax())],
            "size",
            "the person's size or position clearly differs from the source, "
            f"head and shoulders are about {int(np.nanmedian(distances))} px off",
            6,
            "high",
        )
    return result
