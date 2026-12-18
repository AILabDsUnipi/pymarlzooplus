from __future__ import annotations

import unittest

import numpy as np

from pymarlzooplus.utils.environments.episode_utils import apply_time_limit, episode_end_info


class TestEpisodeEndings(unittest.TestCase):
    """Check both Gym signatures and native-terminal precedence without simulators."""

    def test_terminal_truncation_and_limit_truth_table(self) -> None:
        """Require ordinary, terminal, truncated, and coincident endings to stay distinct.

        Returns:
            None: Checks scalar, list, tuple, and NumPy agent flags without mutating
            native observations, rewards, or diagnostics.
        """
        for terminal in (False, True):
            for truncated in (False, True):
                for capped in (False, True):
                    for representation in (bool, list, tuple, np.asarray):
                        with self.subTest(
                            terminal=terminal,
                            truncated=truncated,
                            cap=capped,
                            representation=representation,
                        ):
                            term = (terminal if representation is bool
                                    else representation([terminal] * 2))
                            trunc = (truncated if representation is bool
                                     else representation([truncated] * 2))
                            observation = np.arange(6, dtype=np.float32).reshape(2, 3)
                            reward = [1.0, 2.0]
                            source = {"metric": 7, "TimeLimit.truncated": False}
                            obs, rew, done, info = apply_time_limit(
                                (observation, reward, term, trunc, source),
                                capped,
                            )
                            expected_stop = terminal or truncated or capped
                            expected_bootstrap = (truncated or capped) and not terminal
                            self.assertIs(obs, observation)
                            self.assertIs(rew, reward)
                            self.assertEqual(source, {"metric": 7, "TimeLimit.truncated": False})
                            self.assertIsNot(info, source)
                            self.assertEqual(info["metric"], 7)
                            self.assertEqual(info["TimeLimit.truncated"], expected_bootstrap)
                            self.assertEqual(bool(np.all(done)), expected_stop)
                            self.assertEqual(
                                episode_end_info(terminal, truncated or capped),
                                {"episode_limit": expected_bootstrap},
                            )

    def test_legacy_and_nested_limits_preserve_existing_truncation(self) -> None:
        """Keep a backend timeout even when another wrapper reaches its cap on that step.

        Returns:
            None: True legacy terminal states remain terminal and plain continuing
            transitions become truncations only when a collection cap is applied.
        """
        for done, truncated in ((False, False), (True, False), (True, True)):
            for capped in (False, True):
                with self.subTest(done=done, truncated=truncated, cap=capped):
                    first = apply_time_limit(
                        (None, 1, done, {"TimeLimit.truncated": truncated}),
                        capped,
                    )
                    second = apply_time_limit(first, capped)
                    self.assertEqual(first, second)
                    self.assertEqual(first[2], done or capped)
                    self.assertEqual(
                        first[3]["TimeLimit.truncated"],
                        truncated or (capped and not done),
                    )

    def test_agent_flags_keep_all_agent_gym_aggregation(self) -> None:
        """Do not confuse one agent ending with a terminal cooperative team.

        Returns:
            None: Mixed scalar/vector flags broadcast correctly; external limits
            end unfinished agents without converting the team to a terminal state.
        """
        cases = (
            ([True, False], [False, False], False, [True, False], False),
            ([True, False], [False, False], True, [True, True], True),
            ([True, False], [False, True], False, [True, True], True),
            ([True, True], [False, True], True, [True, True], False),
            (False, [False, False], True, [True, True], True),
        )
        for terminal, truncated, capped, expected_done, expected_limit in cases:
            with self.subTest(terminal=terminal, truncated=truncated, cap=capped):
                result = apply_time_limit((None, 0, terminal, truncated, {}), capped)
                self.assertEqual(result[2], expected_done)
                self.assertEqual(result[3]["TimeLimit.truncated"], expected_limit)

    def test_invalid_flag_shapes_fail_explicitly(self) -> None:
        """Reject empty teams and batch-shaped flags instead of guessing an ending.

        Returns:
            None: Malformed backend results raise a useful ValueError.
        """
        for flags in ([], [[False, False]], np.zeros((2, 2), dtype=bool)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                apply_time_limit((None, 0, flags, False, {}), False)
        with self.assertRaises(ValueError):
            apply_time_limit((None, 0, False), False)
