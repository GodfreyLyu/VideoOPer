import importlib
import os
import sys
from pathlib import Path

from shared.errors import Stop
from shared.project_config import REPOSITORY

ALREADY_SWITCHED = "_VIDEOOPER_REEXEC"


def can_import(packages):
    try:
        for package in packages:
            importlib.import_module(package)
    except ImportError:
        return False
    return True


def other_python():
    repository_python = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return os.environ.get("PY") or str(REPOSITORY / ".venv" / repository_python)


def ensure_packages(*packages):
    """Restarts the command with the Python program named in PY, or the one in .venv."""
    if can_import(packages):
        return
    python = other_python()
    if os.environ.get(ALREADY_SWITCHED) or not Path(python).exists():
        raise Stop(
            f"this needs a Python with {', '.join(packages)}. Install the dependencies first: "
            f"python3 -m pip install -r {REPOSITORY / 'requirements.txt'}"
        )
    os.environ[ALREADY_SWITCHED] = "1"
    os.execv(python, [python, "-B", *sys.argv])
