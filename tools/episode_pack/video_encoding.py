from shared.video_colors import BT709_TAGS

WITHOUT_METADATA = ("-map_metadata", "-1", "-movflags", "+faststart")
STANDARD_COLORS = ("-pix_fmt", "yuv420p", *BT709_TAGS, *WITHOUT_METADATA)
DIALOGUE_SOUND = ("-c:a", "aac", "-b:a", "256k", *WITHOUT_METADATA)
