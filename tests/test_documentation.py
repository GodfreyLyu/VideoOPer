import json
import re

import support

from shared.project_config import DEFAULTS, merge_config

SCRIPTS = sorted(path.name for path in support.TOOLS_FOLDER.glob("*.py"))
PAGES = [
    support.REPOSITORY / "README.md",
    *sorted((support.REPOSITORY / "docs").glob("*.md")),
    *sorted((support.REPOSITORY / "templates").rglob("*.md")),
]


class DocumentationTest(support.unittest.TestCase):
    def test_names_only_scripts_that_exist(self):
        modules = {path.name for path in support.REPOSITORY.rglob("*.py")}
        for page in PAGES:
            named = set(re.findall(r"\b(\w+\.py)\b", page.read_text(encoding="utf-8")))
            self.assertLessEqual(named, modules, page.name)

    def test_the_readme_introduces_every_script(self):
        text = PAGES[0].read_text(encoding="utf-8")
        for script in SCRIPTS:
            self.assertIn(script, text)

    def test_links_and_pictures_exist(self):
        for page in PAGES:
            for target in re.findall(r"\]\(([^)#:]+)\)", page.read_text(encoding="utf-8")):
                self.assertTrue((page.parent / target).exists(), f"{page.name}: {target}")

    def test_the_template_config_is_valid(self):
        template = support.REPOSITORY / "templates/project/videooper.json"
        merge_config(DEFAULTS, json.loads(template.read_text(encoding="utf-8")))


class HelpTest(support.unittest.TestCase):
    def test_every_script_explains_itself(self):
        for script in SCRIPTS:
            text = support.run_successfully(support.run_tool(script, "--help"))
            self.assertIn("usage: " + script, text)

    def test_the_demo_explains_itself(self):
        demo = support.REPOSITORY / "examples/make_demo.py"
        self.assertIn("no real people", support.run_successfully(support.run_python(demo, "--help")))
