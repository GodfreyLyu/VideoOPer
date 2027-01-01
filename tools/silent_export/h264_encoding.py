from collections import Counter
from fractions import Fraction

from shared.video_colors import BT709_TAGS, RGB_TO_BT709
from silent_export.picture_pipe import encode_pictures, raw_picture_command

QUALITY = ("-preset", "slow", "-crf", "14")


def nested_sum(terms):
    if len(terms) == 1:
        return terms[0]
    middle = len(terms) // 2
    return f"({nested_sum(terms[:middle])}+{nested_sum(terms[middle:])})"


def start_time_expression(durations, usual):
    changes = [f"{length - usual}*gte(N,{frame + 1})" for frame, length in enumerate(durations[:-1]) if length != usual]
    return nested_sum([f"N*{usual}", *changes])


def usual_duration(times):
    return Counter(times.durations).most_common(1)[0][0]


def timing_options(times):
    usual = usual_duration(times)
    time_base = f"1/{times.timescale}"
    filters = f"{RGB_TO_BT709},setsar=1,settb={time_base},setpts='{start_time_expression(times.durations, usual)}'"
    last = len(times.durations) - 1
    last_length = f"setts=duration=if(eq(N\\,{last})\\,{times.durations[-1]}\\,DURATION)"
    options = ["-vf", filters, "-fps_mode", "passthrough", "-enc_time_base", time_base]
    return [*options, "-video_track_timescale", str(times.timescale), "-bsf:v", last_length]


def encoder_command(file, size, times):
    usual_rate = Fraction(times.timescale, usual_duration(times))
    command = [*raw_picture_command(size, usual_rate), *timing_options(times)]
    command += ["-an", "-map_metadata", "-1", "-c:v", "libx264", "-bf", "0", *QUALITY]
    return [*command, "-pix_fmt", "yuv420p", *BT709_TAGS, "-movflags", "+faststart", str(file)]


def encode_film(file, size, pictures, times):
    encode_pictures(encoder_command(file, size, times), pictures)
