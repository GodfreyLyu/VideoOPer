import numpy as np

from clip_check.suspects import flagged_ranges
from shared.measuring_canvas import CANVAS_WIDTH

BLACK = 14
SURE_HAND = 0.5
USUAL_HANDS = 2


def edge_brightness(clip):
    pictures = clip.half_size
    return {
        "left": pictures[:, :, :2].mean((1, 2, 3)),
        "right": pictures[:, :, -2:].mean((1, 2, 3)),
        "top": pictures[:, :2].mean((1, 2, 3)),
        "bottom": pictures[:, -2:].mean((1, 2, 3)),
    }


def find_black_edges(clip, suspects):
    black = [edge for edge, brightness in edge_brightness(clip).items() if np.median(brightness) < BLACK]
    if black:
        text = "black line or bar at the " + ", ".join(black)
        suspects.add(0, clip.duration, clip.duration / 2, "black edge", text, 2, "high")


def hands_per_frame(clip):
    return np.array([sum(hand["conf"] > SURE_HAND for hand in people.get("hands", [])) for people in clip.people])


def most_hands_expected(source):
    return max(USUAL_HANDS, int(np.percentile(hands_per_frame(source), 98))) if source else USUAL_HANDS


def find_extra_hands(clip, source, suspects):
    times, hands = clip.frame_times, hands_per_frame(clip)
    expected = most_hands_expected(source)
    for first, last in flagged_ranges(hands > expected, times, 0.08):
        text = f"{hands[first : last + 1].max()} hands detected"
        text += f", the source has at most {expected}" if source else ""
        suspects.add(times[first], times[last], times[(first + last) // 2], "hand count", text, 2, "low")
    return {"hands_max": int(hands.max())}


def leaves_the_frame(face):
    x, y, size = face
    return y - size * 0.75 < 0 or x - size * 0.6 < 0 or x + size * 0.6 > CANVAS_WIDTH


def find_cropped_heads(clip, suspects):
    times = clip.frame_times
    faces = [clip.face_near(seconds) for seconds in times]
    cropped = np.array([face is not None and leaves_the_frame(face) for face in faces])
    for first, last in flagged_ranges(cropped, times, 0.3):
        text = "the head touches the edge or leaves the frame"
        suspects.add(times[first], times[last], times[(first + last) // 2], "cropped", text, 2, "medium")
    return {"face_seen_share": round(float(np.mean([face is not None for face in faces])), 2)}


def check_framing(clip, source, suspects):
    find_black_edges(clip, suspects)
    return find_extra_hands(clip, source, suspects) | find_cropped_heads(clip, suspects)
