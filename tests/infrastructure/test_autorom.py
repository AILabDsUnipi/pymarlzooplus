from __future__ import annotations

import subprocess
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, call, patch

from tests.helpers import autorom_run
from tests.helpers.environment_configs import pettingzoo_non_fully_coop_env_atari_keys


class TestAutoROM(unittest.TestCase):
    """Exercise the CI installer's retry and verification rules without simulator downloads."""

    def setUp(self) -> None:
        """Substitute the installer, delay and emulator at their external boundaries.

        Returns:
            None: Each test begins with a successful installer exit and empty logs.
        """
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.install = stack.enter_context(patch.object(subprocess, "run"))
        self.install.return_value = subprocess.CompletedProcess(["AutoROM"], 0)
        self.sleep = stack.enter_context(patch.object(autorom_run, "sleep"))
        self.load = stack.enter_context(patch.object(autorom_run, "import_module"))
        self.create_env = self.load.return_value.parallel_env
        self.errors = stack.enter_context(redirect_stderr(StringIO()))
        stack.enter_context(redirect_stdout(StringIO()))

    def test_partial_installation_is_rechecked_after_retry(self) -> None:
        """Reproduce a zero exit with Space Invaders missing and recover on the next attempt.

        Returns:
            None: Both games must load on the same attempt and every opened game must close.
        """
        first, second, third = Mock(), Mock(), Mock()
        self.create_env.side_effect = [
            first,
            OSError("rom space_invaders is not installed"),
            second,
            third,
        ]
        self.assertEqual(autorom_run.run_autorom_with_auto_yes(), 0)
        self.assertEqual(self.install.call_count, 2)
        self.sleep.assert_called_once_with(5)
        games = [
            call("pettingzoo.atari.entombed_cooperative_v3"),
            call("pettingzoo.atari.space_invaders_v2"),
        ]
        self.assertEqual(self.load.call_args_list, games * 2)
        for env in (first, second, third):
            env.close.assert_called_once_with()

    def test_missing_rom_exhausts_retries_even_with_zero_exit(self) -> None:
        """Fail the installation step when AutoROM silently leaves the ROM directory empty.

        Returns:
            None: Verifies the final failure, delay schedule and missing game diagnostic.
        """
        self.create_env.side_effect = OSError("rom entombed is not installed")
        self.assertEqual(autorom_run.run_autorom_with_auto_yes(), 1)
        self.assertEqual(self.install.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(5), call(10), call(20)])
        self.assertIn("entombed", self.errors.getvalue())

    def test_installer_errors_do_not_start_verification(self) -> None:
        """Retry installer failures and timeouts before attempting to open a game.

        Returns:
            None: Only the successful attempt may create the two observation environments.
        """
        self.install.side_effect = [
            subprocess.CalledProcessError(1, "AutoROM"),
            subprocess.TimeoutExpired("AutoROM", 30),
            self.install.return_value,
        ]
        self.assertEqual(autorom_run.run_autorom_with_auto_yes(), 0)
        self.install.assert_called_with(["AutoROM", "--accept-license"], check=True, timeout=30)
        self.assertEqual(self.sleep.call_args_list, [call(5), call(10)])
        self.assertEqual(self.create_env.call_count, 2)

    def test_api_suite_verifies_additional_games_without_waiting_on_success(self) -> None:
        """Check the larger set of ROMs needed by environment and training jobs.

        Returns:
            None: The complete API list must open and close on the first attempt.
        """
        self.assertEqual(autorom_run.run_autorom_with_auto_yes(all_games=True), 0)
        self.install.assert_called_once()
        self.sleep.assert_not_called()
        games = ["entombed_cooperative_v3", "space_invaders_v2"]
        games.extend(pettingzoo_non_fully_coop_env_atari_keys)
        expected = [call(f"pettingzoo.atari.{game}") for game in games]
        self.assertEqual(self.load.call_args_list, expected)
        self.assertEqual(self.create_env.return_value.close.call_count, len(games))
