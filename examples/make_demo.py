#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

TOOLS_FOLDER = Path(__file__).resolve().parents[1] / "tools"


def main():
    sys.path.insert(0, str(TOOLS_FOLDER))
    from shared.python_environment import ensure_packages

    ensure_packages("numpy", "cv2")
    from demo_project import make_demo, print_next_commands

    parser = argparse.ArgumentParser(
        description="Make a demo project that runs through the whole workflow. "
        "Every picture and sound is drawn by this script, with no real people"
    )
    parser.add_argument("folder", help="new folder for the demo project")
    print_next_commands(make_demo(parser.parse_args().folder))


if __name__ == "__main__":
    main()
