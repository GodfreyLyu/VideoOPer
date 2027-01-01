import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from functools import cache
from pathlib import Path
from typing import NamedTuple

REPOSITORY = Path(__file__).resolve().parents[1]
TOOLS_FOLDER = REPOSITORY / "tools"
SCRATCH = Path(tempfile.mkdtemp(prefix="videooper_test_")).resolve()
PROJECT_FOLDER = SCRATCH / "project"
PROJECT_FOLDER.mkdir()
atexit.register(shutil.rmtree, SCRATCH, ignore_errors=True)
os.environ["VIDEOOPER_ROOT"] = str(PROJECT_FOLDER)
os.environ["VIDEOOPER_PEOPLE_CACHE"] = str(SCRATCH / "people_cache")
sys.path.insert(0, str(TOOLS_FOLDER))

needs_apple_vision = unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and the Xcode command line tools"
)


class ToolResult(NamedTuple):
    exit_code: int
    text: str


def run_python(script, *arguments, folder=None):
    environment = {name: value for name, value in os.environ.items() if name != "VIDEOOPER_ROOT"}
    process = subprocess.run(
        [sys.executable, "-B", str(script), *map(str, arguments)],
        capture_output=True,
        text=True,
        cwd=folder or SCRATCH,
        env=environment,
    )
    return ToolResult(process.returncode, process.stdout + process.stderr)


def run_tool(name, *arguments, folder=None):
    return run_python(TOOLS_FOLDER / name, *arguments, folder=folder)


def run_successfully(result):
    if result.exit_code:
        raise AssertionError(result.text)
    return result.text


@cache
def demo_project():
    project = SCRATCH / "demo"
    run_successfully(run_python(REPOSITORY / "examples/make_demo.py", project))
    return project


@cache
def demo_with_colors():
    project = demo_project()
    run_successfully(run_tool("match_colors.py", project / "EP01/Phase5/edit/film.json"))
    return project


@cache
def joined_demo():
    project = demo_with_colors()
    run_successfully(run_tool("join_film.py", project / "EP01/Phase5/edit/film.json"))
    return project


@cache
def small_clip(name="clip.mp4", seconds=2, frame_rate=24, size="90x160", sound=False):
    from shared.ffmpeg import run_ffmpeg

    picture = ("-f", "lavfi", "-i", f"testsrc=size={size}:rate={frame_rate}:duration={seconds}")
    tone = ("-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}") if sound else ()
    run_ffmpeg(*picture, *tone, "-pix_fmt", "yuv420p", PROJECT_FOLDER / name)
    return name


def clip_without_frames(name, size="90x160"):
    """Lets FFmpeg copy a clip without its key frames, so that no frame can be decoded."""
    from shared.ffmpeg import run_ffmpeg

    clip = PROJECT_FOLDER / small_clip(f"whole_{size}.mp4", size=size)
    run_ffmpeg("-i", clip, "-c", "copy", "-bsf:v", "noise=drop=key", "-y", PROJECT_FOLDER / name)
    return name


def turn_clip(clip, turned, degrees):
    """Lets FFmpeg copy a clip with a rotation flag that says to turn it, as a phone does."""
    from shared.ffmpeg import run_ffmpeg

    run_ffmpeg("-display_rotation", degrees, "-i", clip, "-c", "copy", "-y", turned)


class TemporaryFolderTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="videooper_test_", dir=SCRATCH)
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()


class StopTest(unittest.TestCase):
    def assert_stops(self, message, function, *arguments, **options):
        from shared.errors import Stop

        with self.assertRaises(Stop) as stopped:
            function(*arguments, **options)
        self.assertIn(message, str(stopped.exception))
