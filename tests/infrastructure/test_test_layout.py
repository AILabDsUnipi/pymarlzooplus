from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Dict, Iterator, List, Set, Tuple

import yaml

from tests.helpers.paths import REPO_ROOT, TEST_ROOT
from tests.run_core_tests import MODULES


DOMAINS = {
    "algorithms",
    "components",
    "environments",
    "images",
    "infrastructure",
    "plotting",
    "rendering",
    "runners",
    "runtime",
    "utilities",
}
VERSIONS = tuple("3.{}".format(minor) for minor in range(8, 15))


def workflow_documents() -> Iterator[Tuple[Path, dict]]:
    """Read workflow configuration without YAML 1.1 converting the 'on' key to True.

    Yields:
        Tuple[Path, dict]: Workflow path and its mappings/lists of scalar strings.
    """
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        yield path, yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def workflow_commands(document: dict) -> Iterator[str]:
    """Extract executable step text, excluding path filters and documentation.

    Args:
        document: Parsed workflow containing job and step mappings.

    Yields:
        str: Shell commands from each run step in the workflow.
    """
    for job in document.get("jobs", {}).values():
        for step in job.get("steps", []):
            if "run" in step:
                yield step["run"]


def referenced_modules(command: str) -> Iterator[str]:
    """Resolve test-module references without importing simulators or launching tests.

    Class/method suffixes are trimmed, including the algorithm matrix's dynamic
    class suffix. File-based Python invocations are converted to dotted names.

    Args:
        command: A workflow's executable shell text.

    Yields:
        str: The existing module prefix, or the unresolved name for a useful failure.
    """
    dotted = re.findall(r"\btests\.[A-Za-z_][A-Za-z_0-9.]*", command)
    files = re.findall(r"(?<![A-Za-z_0-9./])tests/[A-Za-z_0-9/]+\.py\b", command)
    for name in dotted + [path[:-3].replace("/", ".") for path in files]:
        parts = name.rstrip(".").split(".")
        while len(parts) > 1:
            if REPO_ROOT.joinpath(*parts).with_suffix(".py").is_file():
                yield ".".join(parts)
                break
            parts.pop()
        else:
            yield name


class TestTestLayout(unittest.TestCase):
    """Prevent moved/new modules and reusable workflow calls from silently losing CI coverage."""

    def test_test_files_belong_to_importable_domain_packages(self) -> None:
        """Require behavior-based placement and regular packages for unittest module paths.

        Returns:
            None: Invalid placement or a missing package initializer fails the test.
        """
        for path in sorted(TEST_ROOT.rglob("test_*.py")):
            with self.subTest(path=path.relative_to(REPO_ROOT)):
                relative = path.relative_to(TEST_ROOT)
                self.assertGreater(len(relative.parts), 1)
                self.assertIn(relative.parts[0], DOMAINS)
                for parent in path.parents:
                    if parent == REPO_ROOT:
                        break
                    self.assertTrue((parent / "__init__.py").is_file())

    def test_every_module_has_an_executable_suite_or_workflow_entry(self) -> None:
        """Check real invocation text so a path-filter mention alone cannot count as coverage.

        Returns:
            None: Every test module must resolve through the core suite or a CI command.
        """
        self.assertEqual(len(MODULES), len(set(MODULES)), "Duplicate core-suite module")
        covered: Set[str] = set(MODULES)
        core_invoked = False
        for path, document in workflow_documents():
            for command in workflow_commands(document):
                for name in referenced_modules(command):
                    with self.subTest(workflow=path.name, module=name):
                        module_path = REPO_ROOT.joinpath(*name.split(".")).with_suffix(".py")
                        self.assertTrue(module_path.is_file(), name)
                    covered.add(name)
                    core_invoked = core_invoked or name == "tests.run_core_tests"
        self.assertTrue(core_invoked, "The core suite itself must have a CI invocation")
        for name in MODULES:
            module_path = REPO_ROOT.joinpath(*name.split(".")).with_suffix(".py")
            self.assertTrue(module_path.is_file(), name)
        discovered = {
            ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            for path in TEST_ROOT.rglob("test_*.py")
        }
        self.assertEqual(discovered - covered, set(), "Test modules missing from CI")

    def test_local_reusable_workflows_and_inputs_resolve(self) -> None:
        """Validate local job calls against the called workflow's declared inputs.

        Returns:
            None: Missing workflows, unknown inputs and absent required inputs fail.
        """
        documents = {
            path.relative_to(REPO_ROOT).as_posix(): document
            for path, document in workflow_documents()
        }
        for path, document in documents.items():
            for job_name, job in document.get("jobs", {}).items():
                target = job.get("uses", "")
                if not target.startswith("./.github/workflows/"):
                    continue
                with self.subTest(workflow=path, job=job_name):
                    self.assertIn(target[2:], documents)
                    callee = documents[target[2:]]
                    self.assertIn("workflow_call", callee["on"])
                    declared = callee["on"]["workflow_call"].get("inputs", {})
                    supplied = job.get("with", {})
                    required = {
                        name
                        for name, options in declared.items()
                        if options.get("required") == "true" and "default" not in options
                    }
                    self.assertTrue(required <= set(supplied), required - set(supplied))
                    self.assertTrue(set(supplied) <= set(declared), set(supplied) - set(declared))

    def test_supported_python_versions_cover_core_and_environment_api(self) -> None:
        """Keep Python 3.8-3.14 entry points connected to shared API setup and core tests.

        Returns:
            None: Each version must exist in both the core matrix and an API caller.
        """
        documents: Dict[str, dict] = {
            path.name: document for path, document in workflow_documents()
        }
        matrix: List[dict] = documents["test_python_compatibility.yml"]["jobs"]["core"][
            "strategy"
        ]["matrix"]["include"]
        self.assertTrue(set(VERSIONS) <= {row["python"] for row in matrix})
        api_workflow = "./.github/workflows/test_environment_api.yml"
        for version in VERSIONS:
            filename = "test.yml" if version == "3.8" else "test_{}.yml".format(version)
            with self.subTest(version=version):
                calls = [
                    job
                    for job in documents[filename]["jobs"].values()
                    if job.get("uses") == api_workflow
                ]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["with"]["python-version"], version)
        commands = "\n".join(workflow_commands(documents["test_environment_api.yml"]))
        self.assertIn("tests.environments.test_envs_api", set(referenced_modules(commands)))


if __name__ == "__main__":
    unittest.main()
