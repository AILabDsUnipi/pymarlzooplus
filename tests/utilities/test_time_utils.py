from __future__ import annotations

import unittest
from unittest import mock

from pymarlzooplus.utils.runtime import time_utils


class TestTimeUtils(unittest.TestCase):
    """Check progress estimates and duration boundaries without waiting for wall time."""

    def test_duration_units_and_fractional_seconds(self) -> None:
        """Format exact unit boundaries and discard fractional seconds consistently.

        Returns:
            None: Known durations preserve the existing human-readable unit spelling.
        """
        cases = (
            (0, "0 seconds"),
            (0.9, "0 seconds"),
            (59.9, "59 seconds"),
            (60, "1 minutes, 0 seconds"),
            (3600, "1 hours, 0 seconds"),
            (3661.9, "1 hours, 1 minutes, 1 seconds"),
            (90061, "1 days, 1 hours, 1 minutes, 1 seconds"),
        )
        for duration, expected in cases:
            with self.subTest(duration=duration):
                self.assertEqual(time_utils.time_str(duration), expected)

    def test_remaining_time_uses_progress_since_resume(self) -> None:
        """Use elapsed time and newly completed steps rather than the absolute counter.

        Returns:
            None: Fresh and resumed examples match independently calculated throughput.
        """
        with mock.patch.object(time_utils.time, "time", return_value=130.0):
            self.assertEqual(time_utils.time_left(120.0, 0, 20, 100), "40 seconds")
            self.assertEqual(time_utils.time_left(100.0, 200, 230, 300), "1 minutes, 10 seconds")

    def test_no_progress_and_completed_runs_have_no_estimate(self) -> None:
        """Return the documented placeholder before progress and after reaching the budget.

        Returns:
            None: Zero progress, resumed counters and counter resets cannot divide by zero
            or report a fabricated duration. Completed runs do not consult the clock.
        """
        for start, current, maximum in ((0, 0, 100), (100, 100, 200), (100, 99, 200)):
            with self.subTest(start=start, current=current):
                with mock.patch.object(time_utils.time, "time", return_value=130.0):
                    self.assertEqual(time_utils.time_left(100.0, start, current, maximum), "-")
        with mock.patch.object(time_utils.time, "time") as clock:
            self.assertEqual(time_utils.time_left(100.0, 0, 100, 100), "-")
            self.assertEqual(time_utils.time_left(100.0, 0, 101, 100), "-")
        clock.assert_not_called()

    def test_remaining_time_is_capped_at_one_hundred_days(self) -> None:
        """Bound estimates when a tiny measured throughput would imply an extreme duration.

        Returns:
            None: The established 100-day cap remains independent of the run's step scale.
        """
        with mock.patch.object(time_utils.time, "time", return_value=1e12):
            self.assertEqual(time_utils.time_left(0.0, 0, 1, 1000), "100 days, 0 seconds")


if __name__ == "__main__":
    unittest.main()
