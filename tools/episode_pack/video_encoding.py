WITHOUT_METADATA = ("-map_metadata", "-1", "-movflags", "+faststart")
STANDARD_COLORS = (
    *("-pix_fmt", "yuv420p"),
    *("-color_primaries", "bt709"),
    *("-color_trc", "bt709"),
    *("-colorspace", "bt709"),
    *WITHOUT_METADATA,
)
DIALOGUE_SOUND = ("-c:a", "aac", "-b:a", "256k", *WITHOUT_METADATA)
