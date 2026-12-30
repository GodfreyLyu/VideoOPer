import os
from functools import cache
from pathlib import Path

from shared.errors import Stop
from shared.project_config import CONFIG, CONFIG_NAME

FONTS_BY_LANGUAGE_COVERAGE = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/arial.ttf",
)


@cache
def font_file():
    for path in (os.environ.get("FONT"), CONFIG["font"], *FONTS_BY_LANGUAGE_COVERAGE):
        if path and Path(path).is_file():
            return path
    raise Stop(f"cannot find a font. Set font in {CONFIG_NAME} to the path of a font file")
