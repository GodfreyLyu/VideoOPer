from episode_pack.delivery_folder import COMPARISON
from episode_pack.video_encoding import STANDARD_COLORS
from shared.ffmpeg import run_ffmpeg
from shared.fonts import font_file
from shared.video_colors import BT709_LABELS, conversion_options

COMPARISON_SIZE = [1080, 1030]
BACKGROUND, SOURCE_COLOR, FILM_COLOR = "0x121A1C", "0xC9B891", "0x7FE0BE"
FIT_HALF = ("w=540", "h=960", "force_original_aspect_ratio=decrease", "flags=area")
TO_BT709 = ("out_color_matrix=bt709", "out_range=tv")


def fit_half(video):
    scale = ":".join([*FIT_HALF, *conversion_options(video), *TO_BT709])
    return f"scale={scale},pad=540:960:(ow-iw)/2:(oh-ih)/2:color={BACKGROUND},setsar=1"


def text_filter(text, left, top, size, color):
    return f"drawtext=fontfile='{font_file()}':text='{text}':fontsize={size}:fontcolor={color}:x={left}:y={top}"


def clock_filter():
    return f"drawtext=fontfile='{font_file()}':text='%{{pts\\:flt}} s':fontsize=22:fontcolor=0xB0B8B8:x=880:y=24"


def opening_placeholder(delivery):
    if not delivery.opening_frames:
        return "[r]null"
    message = text_filter("No opening in the source", "(w-text_w)/2", 460, 34, SOURCE_COLOR)
    return (
        f"color=c={BACKGROUND}:s=540x960:r={delivery.picture.frame_rate:g}:d={delivery.opening_seconds:.6f},"
        f"{message},format=yuv420p,setsar=1[g];[g][r]concat=n=2:v=1"
    )


def source_half(delivery):
    main_frames = delivery.picture.frame_count - delivery.opening_frames
    return (
        f"[0:v]fps={delivery.picture.frame_rate:g},{fit_half(delivery.source.video)},trim=end_frame={main_frames},"
        f"setpts=PTS-STARTPTS,format=yuv420p[r];{opening_placeholder(delivery)},"
        f"tpad=stop_mode=clone:stop_duration={delivery.source.missing_seconds + 1:.3f}[l];"
    )


def side_by_side(delivery):
    source_title = text_filter("Source", 22, 20, 28, SOURCE_COLOR)
    film_title = text_filter(f"{delivery.config.episode} film", 562, 20, 28, FILM_COLOR)
    return (
        f"[1:v]{fit_half(delivery.picture.video)},format=yuv420p[n];[l][n]hstack=2:shortest=1,"
        f"pad=1080:1030:0:70:color={BACKGROUND},{source_title},{film_title},{clock_filter()},{BT709_LABELS}[v]"
    )


def export_comparison(delivery):
    """Lets FFmpeg put the source on the left and the film on the right."""
    source, picture = delivery.source, delivery.picture
    inputs = ("-ss", source.start_seconds, "-i", source.path, "-i", picture.path)
    filters = ("-filter_complex", source_half(delivery) + side_by_side(delivery), "-map", "[v]", "-an")
    bit_rate = ("-b:v", "2300k", "-maxrate", "3500k", "-bufsize", "7000k")
    encoding = ("-frames:v", picture.frame_count, "-c:v", "libx264", "-preset", "slow", *bit_rate)
    run_ffmpeg("-n", *inputs, *filters, *encoding, *STANDARD_COLORS, delivery.folder.video(COMPARISON))
