#!/usr/bin/env python3
import argparse
from pathlib import Path

from shared.errors import Stop
from shared.project_config import CONFIG_NAME, REPOSITORY, TOOLS_FOLDER

TEMPLATE_FOLDER = REPOSITORY / "templates/project"
EMPTY_FOLDERS = ("EP01/source", "EP01/Phase3/raw", "EP01/Phase4/raw", "reference")


def plan_files(project_folder):
    templates = [path for path in sorted(TEMPLATE_FOLDER.rglob("*")) if path.is_file()]
    templates = [path for path in templates if path.name != ".DS_Store"]
    if not templates:
        raise Stop(f"cannot find the template {TEMPLATE_FOLDER}")
    names = [str(path.relative_to(TEMPLATE_FOLDER)) for path in templates]
    return {
        path: project_folder / name.replace("gitignore.txt", ".gitignore")
        for path, name in zip(templates, names, strict=True)
    }


def refuse_to_overwrite(files):
    existing = [str(path) for path in files if path.exists()]
    if existing:
        raise Stop("these files already exist and will not be overwritten: " + ", ".join(existing[:5]))


def fill_in_template(text, project_name):
    return text.replace("{{PROJECT}}", project_name).replace("{{TOOLS}}", str(TOOLS_FOLDER))


def create_project(folder, name=None):
    project_folder = Path(folder).resolve()
    files = plan_files(project_folder)
    refuse_to_overwrite(files.values())
    for template, file in files.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        text = fill_in_template(template.read_text(encoding="utf-8"), name or project_folder.name)
        file.write_text(text, encoding="utf-8")
    for empty_folder in EMPTY_FOLDERS:
        (project_folder / empty_folder).mkdir(parents=True, exist_ok=True)
    return project_folder


def main():
    parser = argparse.ArgumentParser(
        description="Create a video project with a config, progress records, working rules and prompt templates"
    )
    parser.add_argument("folder")
    parser.add_argument("--name", help="project name, the folder name by default")
    options = parser.parse_args()
    project_folder = create_project(options.folder, options.name)
    print(
        f"Created {project_folder}\nRead {project_folder / 'AGENTS.md'} first, "
        f"then fill in {CONFIG_NAME} with the help of docs/config.md."
    )


if __name__ == "__main__":
    main()
