import numpy as np

from clip_check.hand_area import pixels_in_area
from clip_check.suspects import flagged_ranges, index_of_largest
from shared.project_config import CONFIG
from shared.wording import counted

SUSPECT_FLASH = CONFIG["qc"]["flash"]
SUSPECT_JUMP = CONFIG["qc"]["jump"]
SUSPECT_POP = CONFIG["qc"]["pop"]
SMALLEST_MOTION = 0.3
LEAST_POP = 2.2
CELL = 16
CELL_ROWS, CELL_COLUMNS = 20, 11
PIXELS_PER_CELL = CELL * 4
MOST_POPS = 6


def background_brightness(clip):
    pixels = clip.half_size[:, ::4, ::4].astype(np.float32)
    change = pixels.std(0).mean(-1)
    still = change <= np.percentile(change, 40)
    return pixels[:, still].mean(1)[:, ::-1]


def distance_from_local_median(values, reach):
    medians = [np.median(values[max(0, i - reach) : i + reach + 1]) for i in range(len(values))]
    return abs(values - np.array(medians))


def percent_change_start_to_end(brightness):
    edge = max(3, len(brightness) // 10)
    return ((brightness[-edge:].mean(0) / brightness[:edge].mean(0) - 1) * 100).round(1).tolist()


def find_flashes(clip, suspects):
    times = clip.frame_times
    brightness = background_brightness(clip)
    flash = distance_from_local_median(brightness.mean(1), 4)
    for first, last in flagged_ranges(flash > SUSPECT_FLASH, times):
        worst = index_of_largest(flash, first, last)
        text = f"background brightness jumps by {flash[worst]:.1f} levels"
        suspects.add(times[first], times[last], times[worst], "flash", text, 1.5 + flash[worst] / 2, "high")
    return {
        "largest_flash_levels": round(float(flash.max()), 2),
        "brightness_change_start_to_end_pct": percent_change_start_to_end(brightness),
    }


def frame_steps(pixels):
    steps = abs(np.diff(pixels, axis=0)).mean(1)
    return np.r_[steps[0], steps]


def median_of_neighbors(steps, reach=6):
    neighbors = [np.r_[steps[max(0, i - reach) : i], steps[i + 1 : i + reach + 1]] for i in range(len(steps))]
    return np.array([np.median(values) for values in neighbors])


def find_freezes(clip, suspects):
    times = clip.frame_times
    steps = frame_steps(clip.gray.reshape(clip.count, -1))
    usual = median_of_neighbors(steps)
    repeated = (usual > 0.35) & (steps < 0.25 * usual)
    repeated[-1] = False
    for first, last in flagged_ranges(repeated, times):
        text = f"{counted(last - first + 1, 'frame')} with almost no motion"
        suspects.add(times[first], times[last], times[first], "freeze", text, 1 + (last - first), "high")
    return {"repeated_frames": int(repeated.sum())}


def step_ratios(clip, hand_area):
    steps = frame_steps(pixels_in_area(clip.gray, hand_area))
    return steps / (median_of_neighbors(steps) + SMALLEST_MOTION)


def source_jumps_too(source, source_ratios, seconds, ratio):
    frame = source.frame_at(seconds)
    return source_ratios[max(0, frame - 4) : frame + 5].max() > 0.6 * ratio


def find_jumps(clip, source, hand_area, suspects):
    ratios = step_ratios(clip, hand_area)
    source_ratios = step_ratios(source, hand_area) if source else None
    for frame in np.where(ratios > SUSPECT_JUMP)[0]:
        seconds, ratio = clip.frame_times[frame], ratios[frame]
        if source and source_jumps_too(source, source_ratios, seconds, ratio):
            continue
        text = f"the step between two frames is {ratio:.1f} times the steps around it"
        suspects.add(seconds, seconds, seconds, "jump", text, 1 + ratio / 2, "medium")
    return {"largest_step_ratio": round(float(ratios[1:].max()), 2)}


def difference_from_adjacent_frames(gray):
    difference = np.zeros_like(gray)
    difference[1:-1] = abs(gray[1:-1] - (gray[:-2] + gray[2:]) / 2)
    return difference


def average_per_cell(pictures):
    used = pictures[:, : CELL_ROWS * CELL, : CELL_COLUMNS * CELL]
    return used.reshape(len(pictures), CELL_ROWS, CELL, CELL_COLUMNS, CELL).mean((2, 4))


def largest_in_frames_around(cells):
    largest = []
    for frame in range(len(cells)):
        around = [frame + distance for distance in (-4, -3, -2, 2, 3, 4)]
        largest.append(np.max([cells[other] for other in around if 0 <= other < len(cells)], 0))
    return np.stack(largest)


def pop_ratios(clip):
    cells = average_per_cell(difference_from_adjacent_frames(clip.gray))
    ratios = cells / (largest_in_frames_around(cells) + 0.8)
    ratios[cells < LEAST_POP] = 0
    ratios[:4] = 0
    ratios[-4:] = 0
    return ratios


def strongest_cell(ratios, frame):
    row, column = divmod(int(ratios[frame].argmax()), CELL_COLUMNS)
    center = PIXELS_PER_CELL // 2
    return column * PIXELS_PER_CELL + center, row * PIXELS_PER_CELL + center


def find_pops(clip, suspects):
    ratios = pop_ratios(clip)
    strongest = ratios.reshape(clip.count, -1).max(1)
    suspect_frames = np.where(strongest > SUSPECT_POP)[0]
    reported = []
    for frame in sorted(suspect_frames, key=lambda frame: (strongest[frame], frame), reverse=True):
        if len(reported) < MOST_POPS and all(abs(frame - other) > 2 for other in reported):
            reported.append(frame)
            x, y = strongest_cell(ratios, frame)
            text = f"something near ({x},{y}) jumps for only a frame or two"
            seconds = clip.frame_times[frame]
            suspects.add(seconds, seconds, seconds, "pop", text, 0.8 + strongest[frame] / 4, "medium")
    return {"largest_pop_ratio": round(float(ratios.max()), 2)}


def check_picture_stability(clip, source, hand_area, suspects):
    return (
        find_flashes(clip, suspects)
        | find_freezes(clip, suspects)
        | find_jumps(clip, source, hand_area, suspects)
        | find_pops(clip, suspects)
    )
