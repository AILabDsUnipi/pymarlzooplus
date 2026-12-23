from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from email.parser import Parser
from functools import partial
from pathlib import Path
from typing import Optional, Tuple
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]


class TestPackageMetadata(unittest.TestCase):
    """Check real setuptools description output across implicit file encodings.

    Each invocation owns a temporary source tree and generated egg-info directory.
    The production setup script runs unchanged; only its implicit text-file encoding
    is supplied explicitly to make Windows cp1252 behavior reproducible on other hosts.
    """

    def generate_metadata(
        self,
        readme: str,
        requirements: str,
        default_encoding: Optional[str],
    ) -> Tuple[Message, str]:
        """Execute the production setup script and read its real PKG-INFO output.

        Args:
            readme: UTF-8 Markdown source to include as the long description.
            requirements: UTF-8 requirements text, including optional Unicode comments.
            default_encoding: Implicit setup-file decoder, or None for native open behavior.
                Explicit encoding arguments in the production script always take precedence.

        Returns:
            Tuple[Message, str]: Parsed PKG-INFO and the generated requires.txt contents,
                produced without installing dependencies. Older Setuptools versions keep
                requirements only in requires.txt. Temporary inputs and outputs are deleted
                and cwd/argv are restored on exit.
        """
        source = (ROOT / "setup.py").read_bytes()
        with tempfile.TemporaryDirectory(prefix="package-metadata-") as temporary:
            root = Path(temporary)
            setup_path = root / "setup.py"
            setup_path.write_bytes(source)
            (root / "README.md").write_text(readme, encoding="utf-8")
            (root / "requirements.txt").write_text(requirements, encoding="utf-8")
            # Exercise discovery with both namespaces present, including a nested test.
            for package in ("pymarlzooplus", "tests", "tests/plotting"):
                directory = root / package
                directory.mkdir()
                (directory / "__init__.py").touch()
            namespace = {
                "__name__": "__main__",
                "__file__": str(setup_path),
                # functools.partial lets an explicit UTF-8 argument override the locale.
                # Other modules, including setuptools, retain their real file operations.
                "open": (
                    open if default_encoding is None else partial(open, encoding=default_encoding)
                ),
            }
            output = io.StringIO()
            previous_directory = Path.cwd()
            try:
                os.chdir(root)
                with mock.patch.object(sys, "argv", [str(setup_path), "egg_info"]):
                    with redirect_stdout(output), redirect_stderr(output):
                        exec(compile(source, str(setup_path), "exec"), namespace)
                paths = list(root.glob("*.egg-info/PKG-INFO"))
                self.assertEqual(len(paths), 1, output.getvalue())
                packages = (paths[0].parent / "top_level.txt").read_text(encoding="utf-8")
                self.assertEqual(packages.splitlines(), ["pymarlzooplus"])
                return (
                    Parser().parsestr(paths[0].read_text(encoding="utf-8")),
                    (paths[0].parent / "requires.txt").read_text(encoding="utf-8"),
                )
            finally:
                os.chdir(previous_directory)

    def assert_description(self, metadata: Message, expected: str) -> None:
        """Check description text in both observed Setuptools metadata formats.

        Args:
            metadata: Parsed PKG-INFO from the installed Setuptools version.
            expected: Exact UTF-8 README contents supplied to the production setup script.

        Returns:
            None: Compares all Markdown text, including indentation. Setuptools 49 writes
                an RFC822 Description header with eight added spaces after each newline;
                newer versions write the description in the message body.
        """
        if "Description" in metadata:
            description = metadata["Description"].replace("\n        ", "\n")
        else:
            description = metadata.get_payload()
        self.assertEqual(description.rstrip("\n"), expected.rstrip("\n"))

    def test_bundled_readme_is_preserved_in_generated_metadata(self) -> None:
        """Retain the complete supplied README and dependency metadata under every locale.

        Returns:
            None: Real PKG-INFO descriptions exactly match the UTF-8 source, while package
            identity, Python bounds, Markdown content type, and requirements stay consistent.
        """
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        reference, expected_requirements = self.generate_metadata(readme, requirements, "utf-8")
        # Dependencies before the first marker section apply to every supported Python.
        unconditional = expected_requirements.partition("\n[")[0].splitlines()
        self.assertIn("wandb>=0.19.11", unconditional)
        self.assert_description(reference, readme)
        self.assertEqual(reference["Name"], "pymarlzooplus")
        self.assertEqual(reference["Description-Content-Type"], "text/markdown")
        for encoding in (None, "cp1252"):
            with self.subTest(default_encoding=encoding):
                metadata, actual_requirements = self.generate_metadata(
                    readme,
                    requirements,
                    encoding,
                )
                self.assert_description(metadata, readme)
                for field in ("Name", "Version", "Requires-Python", "Description-Content-Type"):
                    self.assertEqual(metadata[field], reference[field])
                self.assertEqual(actual_requirements, expected_requirements)

    def test_unicode_description_and_requirement_comments_are_decoded(self) -> None:
        """Preserve Unicode Markdown and accept valid UTF-8 comments before parsing requirements.

        Returns:
            None: Accents, Greek text, punctuation, and an emoji survive actual metadata
            generation; a Unicode requirement comment cannot trigger a locale decoding error.
        """
        readme = "# \U0001f4c8 Results\n\ncaf\u00e9 \u2014 \u03b1\u03c1\u03c7\u03b5\u03af\u03bf\n"
        requirements = "# \u03b1\u03c1\u03c7\u03b5\u03af\u03bf\nPyYAML\n"
        for encoding in (None, "cp1252", "utf-8"):
            with self.subTest(default_encoding=encoding):
                metadata, actual_requirements = self.generate_metadata(
                    readme,
                    requirements,
                    encoding,
                )
                self.assert_description(metadata, readme)
                self.assertEqual(actual_requirements.strip(), "PyYAML")


if __name__ == "__main__":
    unittest.main()
