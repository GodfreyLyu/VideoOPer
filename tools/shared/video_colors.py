UNTAGGED_MATRIX = "bt709"
UNTAGGED_RANGE = "tv"
BT709_LABELS = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
RGB_TO_BT709 = f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,{BT709_LABELS}"
BT709_TAGS = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")


def is_yuv(video):
    return video["pix"].startswith(("yuv", "nv"))


def has_full_range(video):
    return video["pix"].startswith("yuvj")


def conversion_options(video):
    if not is_yuv(video):
        return []
    colors = video["colors"]
    matrix = [] if colors["matrix"] else [f"in_color_matrix={UNTAGGED_MATRIX}"]
    color_range = colors["range"] or ("pc" if has_full_range(video) else UNTAGGED_RANGE)
    return [*matrix, f"in_range={color_range}"]


def to_rgb(video, *scale_options):
    options = [*scale_options, *conversion_options(video)]
    return f"scale={':'.join(options)},format=rgb24" if options else "format=rgb24"
