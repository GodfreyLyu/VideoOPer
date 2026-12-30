from itertools import pairwise

from shared.errors import Stop


def check_unique_names(parts):
    if len({part.name for part in parts}) < len(parts):
        raise Stop("every part needs its own name")


def check_order(film, part):
    if part.end_frame <= part.first_frame:
        raise Stop(f"to of {part.name} must be later than the end of the previous part")
    if part.source and part.first_frame < film.main_start:
        raise Stop(f"{part.name} has source but starts before main_at_s")


def check_plays_forward(film, part):
    frames = [film.clip_frame(part, film_frame) for film_frame in range(part.first_frame, part.end_frame)]
    if any(later < earlier for earlier, later in pairwise(frames)):
        raise Stop(f"lag of {part.name} changes too fast, the picture would run backwards")


def check_clip_is_long_enough(film, part):
    last_position = film.clip_position(part, part.end_frame - 1)
    if last_position > part.frame_count + 0.5:
        missing = (last_position - part.frame_count) / part.frame_rate
        raise Stop(
            f"{part.name} has only {part.frame_count} frames and does not reach {part.settings['to']} s of the film, "
            f"about {missing:.2f} s are missing"
        )
    if film.clip_position(part, part.first_frame) < -0.5:
        raise Stop(f"{part.name} starts too early, the clip has no picture from before that")


def check_dissolve(film, part, previous):
    if part.source and previous.source:
        raise Stop(
            f"{part.name} and the part before it both follow the source, so a dissolve would ghost the motion. "
            "Use ease_s instead"
        )
    dissolve_end = part.first_frame + round(part.dissolve_seconds * film.fps)
    if film.clip_position(previous, dissolve_end) > previous.frame_count + 0.5:
        raise Stop(
            f"the dissolve of {part.name} needs {part.dissolve_seconds} s more of the previous part, "
            "which is not long enough"
        )


def check_transition(film, part, previous):
    if not part.dissolve_seconds and not part.ease_seconds:
        return
    if previous is None:
        raise Stop("the first part has nothing before it, so it cannot use ease_s or dissolve_s")
    if part.dissolve_seconds:
        check_dissolve(film, part, previous)


def check_part_in_film(film, part, previous):
    check_order(film, part)
    check_plays_forward(film, part)
    check_clip_is_long_enough(film, part)
    check_transition(film, part, previous)
