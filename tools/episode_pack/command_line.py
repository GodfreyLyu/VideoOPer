import argparse
import time
from pathlib import Path

from episode_pack.config_example import EXAMPLE
from episode_pack.delivery_folder import DeliveryFolder
from episode_pack.delivery_notes import write_delivery_notes
from episode_pack.exports import export_everything
from episode_pack.input_checks import check_inputs
from episode_pack.pack_config import read_pack_config
from episode_pack.project_zip import pack_project
from episode_pack.shared_records import HANDOFF, MANIFEST, copy_records_for_test, register_delivery
from episode_pack.verification import verify_delivery
from shared.errors import Stop
from shared.files import json_text, sha256_of
from shared.project_config import PROJECT_FOLDER, path_in_project, require_project
from shared.wording import counted


class ProgressLog:
    def __init__(self):
        self.started = time.time()

    def show(self, message):
        print(f"[{time.time() - self.started:5.1f} s] {message}", flush=True)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Export, verify and pack one approved episode. Uploads nothing and overwrites nothing"
    )
    parser.add_argument("config", nargs="?", help="pack config, such as EP01/Phase5/film_v01/pack.json")
    parser.add_argument("--example", action="store_true", help="print a sample config that explains every item")
    parser.add_argument("--check", action="store_true", help="only check the config and the inputs")
    parser.add_argument("--no-register", action="store_true", help="leave the shared records alone")
    parser.add_argument("--register-only", action="store_true", help="only write the shared records")
    parser.add_argument("--by", help="who is in charge, such as your name or the name of an agent")
    parser.add_argument("--test", metavar="FOLDER", help="write everything, with copies of the records, there")
    parser.add_argument("--rebuild", metavar="FOLDER", help=argparse.SUPPRESS)
    parser.add_argument(
        "--force",
        action="store_true",
        help="skip the recent-change check, once you know that no other task is writing",
    )
    options = parser.parse_args()
    if not options.config and not options.example:
        parser.error("name a config file, or use --example to see a sample")
    return options


def writes_records(options):
    return not (options.no_register or options.rebuild or options.check)


def prepare_base_folder(options):
    if not options.test and not options.rebuild:
        return PROJECT_FOLDER
    base = Path(options.test or options.rebuild).resolve()
    is_used = base.exists() and any(base.iterdir())
    if base == PROJECT_FOLDER or (is_used and not options.register_only):
        raise Stop(f"{base} is not an empty folder")
    base.mkdir(parents=True, exist_ok=True)
    if options.test and not options.register_only:
        copy_records_for_test(base)
    return base


def describe_inputs(delivery):
    picture, project_files = delivery.picture, delivery.project_files
    text = (
        f"Inputs are fine: {picture.frame_count} frames, {picture.frame_rate:g} fps, {picture.seconds:.2f} s, "
        f"opening {delivery.opening_seconds:.2f} s, {counted(len(delivery.dialogue.cues), 'line')} of dialogue"
    )
    if project_files:
        text += f", {counted(len(project_files), 'more file')} for the project zip"
    return text


def describe_exports(delivery):
    opening = ", opening" if delivery.opening_frames else ""
    return f"Exported: with sound, silent{opening}{', comparison' if delivery.source else ''}"


def finish_delivery(delivery, progress):
    folder = delivery.folder
    verification = verify_delivery(delivery)
    progress.show("Every file verified")
    write_delivery_notes(delivery, verification)
    verification["project_zip"] = pack_project(delivery)
    progress.show(f"Project zip: {verification['project_zip']['files']} files, the rebuild is identical")
    verification["sha256"] = {file.name: sha256_of(file) for file in folder.delivered_files()}
    with open(folder.verification, "x", encoding="utf-8") as file:
        file.write(json_text(verification))
    return verification


def print_summary(folder, verification):
    print("\nDelivery folder: " + path_in_project(folder.path))
    for name, sha256 in verification["sha256"].items():
        print(f"  {name}  {sha256[:16]}...")
    print(
        f"Dialogue {verification['loudness_LUFS']} LUFS, peak {verification['true_peak_dBFS']} dBFS. "
        "Not checked: " + ", ".join(verification["not_checked"])
    )


def register(options, folder, config, progress):
    register_delivery(folder, config, options.by, options.force)
    progress.show(f"{MANIFEST} and {HANDOFF} updated")


def pack(options, folder, config, progress):
    delivery = check_inputs(config, folder, bool(options.rebuild))
    progress.show(describe_inputs(delivery))
    if options.check:
        return
    export_everything(delivery)
    progress.show(describe_exports(delivery))
    if options.rebuild:
        return
    verification = finish_delivery(delivery, progress)
    if writes_records(options):
        register(options, folder, config, progress)
    print_summary(folder, verification)
    if writes_records(options):
        print(
            "Whoever is in charge still has to fill in running tasks, approvals and next steps "
            f"in the handoff record, and the summary in {folder.episode}/README.md."
        )


def run():
    options = parse_arguments()
    if options.example:
        print(EXAMPLE)
        return
    require_project()
    if writes_records(options) and not options.by:
        raise Stop("say who is in charge with --by NAME, or add --no-register")
    base = prepare_base_folder(options)
    config = read_pack_config(options.config)
    folder = DeliveryFolder(base, config.episode, config.phase)
    progress = ProgressLog()
    if options.register_only:
        register(options, folder, config, progress)
    else:
        pack(options, folder, config, progress)
