#!/usr/bin/env python3
from shared.python_environment import ensure_packages


def main():
    ensure_packages("numpy", "cv2", "PIL")
    from version_comparison.command_line import run

    run()


if __name__ == "__main__":
    main()
