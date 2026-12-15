from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class TestImportIsolation(unittest.TestCase):
    """Reproduce native-module initialization in an otherwise fresh Python process."""

    def test_scipy_and_numpy_remain_usable_after_project_import_isolation(self) -> None:
        """Keep a real KDTree usable after imports nested in a temporary project namespace.

        Returns:
            None: The child must import native dependencies twice and query a real tree.
        """
        source = textwrap.dedent(
            """
            from types import ModuleType
            from tests.helpers.import_helpers import isolated_project_imports

            with isolated_project_imports({"pymarlzooplus": ModuleType("pymarlzooplus")}):
                from sklearn.neighbors import KDTree
                import numpy.fft
                original_fft = numpy.fft.fft
            from sklearn.neighbors import KDTree as imported_again
            import numpy.fft
            assert imported_again is KDTree
            assert numpy.fft.fft is original_fft
            distances, indices = KDTree([[0.0], [1.0]]).query([[0.25]], k=1)
            assert indices.item() == 0
            assert distances.item() == 0.25
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", source],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
