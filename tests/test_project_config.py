import json
import os
import sys
from unittest import mock

import support

from shared import project_config
from shared.project_config import DEFAULTS, check_film_size, find_project_folder, load_config, merge_config


class MergeConfigTest(support.StopTest):
    def test_keeps_defaults_that_are_not_changed(self):
        merged = merge_config(DEFAULTS, {"qc": {"lag_s": 0.2}})
        self.assertEqual(merged["qc"]["lag_s"], 0.2)
        self.assertEqual(merged["qc"]["jump"], DEFAULTS["qc"]["jump"])

    def test_does_not_change_the_defaults(self):
        merge_config(DEFAULTS, {"qc": {"lag_s": 0.2}})["face"]["refs"].append("portrait.png")
        self.assertEqual(DEFAULTS["qc"]["lag_s"], 0.10)
        self.assertEqual(DEFAULTS["face"]["refs"], [])

    def test_names_the_unknown_item_with_its_section(self):
        self.assert_stops("unknown item in videooper.json: qc.lagg", merge_config, DEFAULTS, {"qc": {"lagg": 1}})

    def test_accepts_any_patch_name(self):
        merged = merge_config(DEFAULTS, {"color_match": {"patches": {"wall": [0, 0, 100, 100]}}})
        self.assertEqual(merged["color_match"]["patches"], {"wall": [0, 0, 100, 100]})


class FilmSizeTest(support.StopTest):
    def test_accepts_vertical_sizes(self):
        for size in ([720, 1280], [1080, 1920]):
            check_film_size(size)

    def test_refuses_other_shapes_and_odd_sizes(self):
        for size in ([1280, 720], [720, 1000], [722, 1282]):
            self.assert_stops("size must be 9:16", check_film_size, size)


class FindProjectTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        (self.folder / "videooper.json").write_text("{}", encoding="utf-8")
        self.clip = self.folder / "EP01/raw/clip.mp4"
        self.clip.parent.mkdir(parents=True)
        self.clip.touch()

    def find(self, *arguments, root=""):
        with mock.patch.dict(os.environ, {"VIDEOOPER_ROOT": root}):
            with mock.patch.object(sys, "argv", ["tool", *map(str, arguments)]):
                return find_project_folder()

    def test_looks_above_the_named_file(self):
        self.assertEqual(self.find(self.clip), self.folder)

    def test_understands_a_file_with_a_second(self):
        self.assertEqual(self.find("--ref", f"{self.clip}@2.5"), self.folder)

    def test_prefers_the_environment_variable(self):
        self.assertEqual(self.find(self.clip, root=str(support.SCRATCH)), support.SCRATCH)

    def test_finds_nothing_outside_a_project(self):
        with mock.patch("pathlib.Path.cwd", return_value=support.SCRATCH):
            self.assertIsNone(self.find("missing.mp4"))


class LoadConfigTest(support.TemporaryFolderTest, support.StopTest):
    def test_uses_defaults_without_a_file(self):
        self.assertEqual(load_config(self.folder), DEFAULTS)

    def test_stops_on_a_broken_file(self):
        (self.folder / "videooper.json").write_text("{", encoding="utf-8")
        self.assert_stops("cannot read", load_config, self.folder)

    def test_reads_a_file(self):
        (self.folder / "videooper.json").write_text(json.dumps({"fps": 25}), encoding="utf-8")
        self.assertEqual(load_config(self.folder)["fps"], 25)


class PathInProjectTest(support.TemporaryFolderTest):
    def test_shortens_only_paths_inside_the_project(self):
        inside = project_config.PROJECT_FOLDER / "EP01/clip.mp4"
        self.assertEqual(project_config.path_in_project(inside), "EP01/clip.mp4")
        self.assertEqual(project_config.path_in_project(self.folder), str(self.folder))


class ToolWithoutProjectTest(support.TemporaryFolderTest):
    def test_asks_for_a_project(self):
        (self.folder / "film.json").write_text("{}", encoding="utf-8")
        result = support.run_tool("join_film.py", self.folder / "film.json", folder=self.folder)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("create_project.py", result.text)

    def test_stops_on_mistakes_in_the_config(self):
        film = self.folder / "film.json"
        film.write_text("{}", encoding="utf-8")
        for config, message in (({"sise": 1}, "unknown item"), ({"size": [1280, 720]}, "9:16")):
            (self.folder / "videooper.json").write_text(json.dumps(config), encoding="utf-8")
            result = support.run_tool("join_film.py", film, "--check")
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn(message, result.text)
