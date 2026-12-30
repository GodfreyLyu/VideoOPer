import numpy as np

from shared.files import sha256_of
from shared.project_config import path_in_project


def rounded(value, digits):
    return None if value is None or np.isnan(value) else round(float(value), digits)


def rounded_list(values, digits):
    return [rounded(value, digits) for value in values]


def describe_face(face):
    return {
        "t": round(float(face.seconds), 3),
        "front": face.is_front_view,
        "sim": round(face.similarity, 3),
        "same": rounded(face.same_angle_similarity, 3),
        "id": rounded(face.identity_similarity, 3),
        "open": round(float(face.mouth_opening), 3),
        "turn": round(float(face.turn), 3),
        "down": round(float(face.down), 3),
        "mark": rounded(face.cheek_lines, 1),
    }


def describe_check(check, scores, notes, chosen):
    names = [path_in_project(path) for path in check.inputs]
    checksums = [sha256_of(path) for path in check.inputs]
    return {
        "clip": names if check.are_images else names[0],
        "clip_sha256": checksums if check.are_images else checksums[0],
        "interval_s": list(check.interval),
        "frames": check.frame_count,
        "faces": scores.faces,
        "front_frames": scores.front_frames,
        "front_similarity": rounded(scores.front_similarity, 3),
        "same_angle_similarity": rounded(scores.same_angle_similarity, 3),
        "speaking_frames": scores.speaking_frames,
        "speaking_cheek_mark": rounded(scores.cheek_lines, 1),
        "notes": notes,
        "sheet": [{"t": round(float(face.seconds), 2), "why": sorted(reasons)} for face, reasons in chosen],
        "per_frame": [describe_face(face) for face in check.faces],
    }


def describe_drift(drift):
    if drift is None:
        return None
    return {
        "t": rounded_list(drift.times, 3),
        "to_start": rounded_list(drift.to_start, 3),
        "to_previous": rounded_list(drift.to_previous, 3),
        "lowest": round(drift.lowest, 3),
        "drops": [{"t": round(seconds, 2), "size": round(size, 3)} for seconds, size in drift.drops],
        "decline": round(drift.decline, 3),
    }


def describe_identity(identity):
    if identity.skipped:
        return {"skipped": identity.skipped}
    return {
        "frames": identity.frames,
        "similarity": rounded(identity.similarity, 3),
        "by_angle": {
            group: {"frames": count, "similarity": round(similarity, 3)}
            for group, (count, similarity) in identity.by_angle.items()
        },
        "drift": describe_drift(identity.drift),
    }


def describe_skin_comparison(face, source_face, ratios):
    times = {"t": round(float(face.seconds), 3), "source_t": round(float(source_face.seconds), 3)}
    return times | {area: rounded(ratio, 3) for area, ratio in ratios.items()}


def describe_skin(skin):
    if skin is None:
        return None
    return {
        "source": path_in_project(skin.source.path),
        "source_interval_s": rounded_list(skin.source.interval, 3),
        "by_area": {
            area: {"frames": count, "ratio": rounded(ratio, 3)} for area, (count, ratio) in skin.by_area.items()
        },
        "per_frame": [describe_skin_comparison(*comparison) for comparison in skin.comparisons],
    }
