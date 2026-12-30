import numpy as np

from shared.wording import counted, late_or_early

NEEDS_EYES = (
    "Still needs eyes: number of fingers, fused fingers, whether contact looks real, and the age and likeness "
    "of the face, above all while speaking, turning or looking down. Numbers cannot settle these."
)


def headline(suspects):
    if not suspects:
        return "**The automatic check found nothing suspect.**"
    return f"**{counted(len(suspects), 'suspect moment')}. Look here first.**"


def time_range(start, end):
    return f"{start:.2f}" if end - start < 0.05 else f"{start:.2f}–{end:.2f}"


def suspect_table(suspects, has_source, source_start):
    if not suspects:
        return []
    source_title, source_line = ("Source (s) | ", " --- |") if has_source else ("", "")
    rows = [f"| Clip (s) | {source_title}Kind | What | Confidence |", f"| --- |{source_line} --- | --- | --- |"]
    for suspect in suspects:
        start, end = suspect["from"], suspect["to"]
        cells = [time_range(start, end)]
        if has_source:
            cells.append(time_range(start + source_start, end + source_start))
        cells += [suspect["kind"], suspect["text"], suspect["confidence"]]
        rows.append(f"| {' | '.join(cells)} |")
    return [*rows, ""]


def describe_alignment(source_seconds, clip_seconds, is_stretched):
    if is_stretched:
        return f", aligned to {source_seconds:.2f} s (stretched {source_seconds / clip_seconds:.3f} times)"
    if source_seconds < clip_seconds:
        return f", hands and person compared only in the first {source_seconds:.2f} s, where the source ends"
    return ""


def describe_clip(result, has_source, is_stretched):
    video, clip_seconds = result["clip_info"], result["clip_duration_s"]
    width, height = video["size"]
    text = f"- {result['clip_frames']} frames, {width}×{height}, {video['fps']:g} fps, {clip_seconds:.2f} s"
    if has_source:
        start, end = result["source_interval_s"]
        text += describe_alignment(end - start, clip_seconds, is_stretched)
    return text


def describe_timing(timing):
    lag = timing["median_lag_s"]
    overall = "cannot be judged" if lag is None else f"{lag:+.2f} s overall (positive means late)"
    return f"- Timing: {overall}, {timing['readable_share']:.0%} of the clip is readable"


def describe_position(position):
    if "wrist_offset_px" not in position:
        return "- Position: too few wrists visible to judge, look at the picture"
    right, down = position["wrist_offset_px"]
    start, end = [tuple(int(value) for value in offset) for offset in position["wrist_offset_start_end_px"]]
    text = f"- Position: hands are off by ({right:.0f} right, {down:.0f} down) px overall, "
    text += f"{start} at the start, {end} at the end"
    if position.get("drift"):
        text += ". **Start and end differ, so the join to the next clip will jump**"
    return text


def describe_size(position):
    if "person_scale" not in position:
        return []
    return [f"- The person is about {position['person_scale']:.2f} times the size in the source"]


def describe_lips(lips):
    if "not_compared" in lips:
        return f"- Lips: not compared, {lips['not_compared']}"
    if "still" in lips:
        return f"- Lips: **{lips['still']}**"
    lag = lips["lag_s"]
    timing = "at the same time" if abs(lag) < 0.005 else late_or_early(lag, lips["lag_at_search_limit"])
    return f"- Lips: opening and closing of the mouth match the source by {lips['match']:.2f}, {timing}"


def describe_stability(stability):
    brightness = np.mean(stability["brightness_change_start_to_end_pct"])
    return (
        f"- Stability: {counted(stability['repeated_frames'], 'repeated frame')}, "
        f"largest background flash {stability['largest_flash_levels']} levels, "
        f"brightness from start to end {brightness:+.1f}%"
    )


def describe_background(match):
    if "result" in match:
        return f"- Against the approved clip: {match['result']}"
    right, down = match["shift_px"]
    return (
        f"- Against the approved clip: background {match['scale']:.3f} times the size, "
        f"moved ({right} right, {down} down) px, brightness {match['brightness_ratio']:.3f} times"
    )


def report_lines(clip_name, result, is_stretched):
    has_source = "source" in result
    source_start = result["source_interval_s"][0] if has_source else 0
    privacy = "It shows source footage, keep it private. " if has_source else ""
    lines = [f"# Clip check: {clip_name}", "", headline(result["suspects"]), ""]
    lines += suspect_table(result["suspects"], has_source, source_start)
    lines += [f"Contact sheet: [sheet.jpg](sheet.jpg). {privacy}All numbers are in `qc.json`.", ""]
    lines += ["Whole clip", "", describe_clip(result, has_source, is_stretched)]
    if has_source:
        lines += [describe_timing(result["timing"]), describe_position(result["position"])]
        lines += describe_size(result["position"])
        lines.append(describe_lips(result["lips"]))
    lines.append(describe_stability(result["steady"]))
    if "match" in result:
        lines.append(describe_background(result["match"]))
    return [*lines, "", NEEDS_EYES]
