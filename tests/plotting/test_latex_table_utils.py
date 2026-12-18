from __future__ import annotations

import copy
import io
import math
import unittest
from contextlib import redirect_stdout

import numpy as np

from pymarlzooplus.utils.plotting.latex_table_utils import compute_stats, print_latex_table


class TestLatexStatistics(unittest.TestCase):
    """Check benchmark normalization and emitted table cells with independent score examples."""

    def test_population_statistics_use_available_means(self) -> None:
        """Normalize scores and scale the standard error without pooling supplied deviations.

        Returns:
            None: Three normalized scores 0, 0.5 and 1 give mean 0.5 and 1.15/sqrt(18)
            spread; missing means and the supplied per-result deviations do not change it.
        """
        mean, spread = compute_stats([(5, 99), (None, 4), (15, None), (25, 0)], 5, 25)
        self.assertAlmostEqual(mean, 0.5)
        self.assertAlmostEqual(spread, 1.15 / math.sqrt(18))
        repeated = compute_stats([(5, 0), (15, 500), (25, 200)], 5, 25)
        self.assertEqual((mean, spread), repeated)

    def test_nonfinite_scores_do_not_contaminate_available_results(self) -> None:
        """Exclude unavailable and nonfinite scores from both the mean and sample count.

        Returns:
            None: Valid scores 0 and 1 retain their known mean and standard error when
            NaN, infinity, negative infinity and missing scores are present.
        """
        scores = [(0, 1), (None, 2), (np.nan, 3), (np.inf, 4), (1, 5), (-np.inf, 6)]
        mean, spread = compute_stats(scores, 0, 1)
        self.assertAlmostEqual(mean, 0.5)
        self.assertAlmostEqual(spread, 1.15 / math.sqrt(8))

    def test_missing_scores_and_degenerate_reference_ranges(self) -> None:
        """Preserve missing-result markers and the existing zero-range normalization rule.

        Returns:
            None: Empty/invalid scores produce NaNs; finite scores produce zeros when
            the supplied normalization range has no positive width.
        """
        for scores in ([], [(None, 1)], [(np.nan, 0), (np.inf, 0)]):
            with self.subTest(scores=scores):
                mean, spread = compute_stats(scores, 0, 1)
                self.assertTrue(math.isnan(mean))
                self.assertTrue(math.isnan(spread))
        for lower, upper in ((3, 3), (4, 3)):
            with self.subTest(lower=lower, upper=upper):
                self.assertEqual(compute_stats([(2, 1), (5, 9)], lower, upper), (0, 0))

    def test_table_order_missing_cells_and_input_ownership(self) -> None:
        """Render algorithm/environment order, absent cells and per-environment normalization.

        Returns:
            None: Exact cells use the requested order and leave supplied score data unchanged.
        """
        environments = {
            "first": {"alpha": [(0, 20)], "beta": [(10, 9)]},
            "second": {"alpha": [(4, None)]},
        }
        original = copy.deepcopy(environments)
        output = io.StringIO()
        with redirect_stdout(output):
            print_latex_table(["beta", "alpha"], environments)
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], r"\textbf{beta} & \(1.00 \pm 0.00\) & N/A \\")
        self.assertEqual(lines[1], r"\textbf{alpha} & \(0.00 \pm 0.00\) & \(0.00 \pm 0.00\) \\")
        self.assertEqual(environments, original)

    def test_table_reference_bounds_ignore_nonfinite_algorithms(self) -> None:
        """Keep a failed algorithm's scores out of another algorithm's normalization range.

        Returns:
            None: Finite scores normalize to 0 and 1; the entirely invalid algorithm is N/A.
        """
        environments = {"task": {"good": [(5, 2), (10, 3)], "bad": [(np.nan, 0), (np.inf, 0)]}}
        output = io.StringIO()
        with redirect_stdout(output):
            print_latex_table(["good", "bad"], environments)
        lines = output.getvalue().splitlines()
        self.assertIn(r"\(0.50 \pm 0.41\)", lines[0])
        self.assertIn("N/A", lines[1])


if __name__ == "__main__":
    unittest.main()
