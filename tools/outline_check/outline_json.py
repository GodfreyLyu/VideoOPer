from shared.project_config import path_in_project


def describe_flash(flash):
    return {
        "frames": flash.frames,
        "kind": flash.worst.kind,
        "worst_frame": flash.worst.frame,
        "box": flash.worst.box,
        "area": flash.worst.area,
        "strength": flash.worst.strength,
    }


def describe_result(masks_path, masks, check, film):
    return {
        "masks": path_in_project(masks_path),
        "film": path_in_project(film.path) if film else None,
        "frames": [masks.numbers[0], masks.numbers[-1]],
        "frame_count": len(masks.numbers),
        "frames_without_mask": masks.missing_numbers,
        "frames_not_judged": masks.unjudged_numbers,
        "frames_with_empty_mask": check.empty_frames,
        "frames_with_full_mask": check.full_frames,
        "faults": [describe_flash(flash) for flash in check.faults],
        "faults_or_motion": [describe_flash(flash) for flash in check.possible_motions],
    }
