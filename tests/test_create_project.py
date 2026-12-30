import json

import support

from shared.project_config import DEFAULTS, merge_config


class CreateProjectTest(support.TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        self.project = self.folder / "series"

    def create(self, *arguments):
        return support.run_tool("create_project.py", self.project, *arguments)

    def read(self, name):
        return (self.project / name).read_text(encoding="utf-8")

    def test_fills_in_every_placeholder(self):
        support.run_successfully(self.create("--name", "My Film"))
        self.assertIn("My Film", self.read("AGENTS.md"))
        self.assertIn(str(support.TOOLS_FOLDER / "check_clip.py"), self.read("AGENTS.md"))
        files = [path for path in self.project.rglob("*") if path.is_file()]
        self.assertEqual([path for path in files if "{{" in path.read_text(encoding="utf-8")], [])

    def test_uses_the_folder_name_and_creates_the_folders(self):
        support.run_successfully(self.create())
        self.assertIn("series", self.read("AGENTS.md"))
        self.assertTrue((self.project / ".gitignore").is_file())
        for folder in ("EP01/source", "EP01/Phase3/raw", "EP01/Phase4/raw", "reference"):
            self.assertTrue((self.project / folder).is_dir(), folder)

    def test_creates_a_valid_config(self):
        support.run_successfully(self.create())
        merge_config(DEFAULTS, json.loads(self.read("videooper.json")))

    def test_never_overwrites(self):
        self.project.mkdir()
        (self.project / "AGENTS.md").write_text("mine", encoding="utf-8")
        result = self.create()
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("will not be overwritten", result.text)
        self.assertEqual(self.read("AGENTS.md"), "mine")
        self.assertFalse((self.project / "videooper.json").exists())
