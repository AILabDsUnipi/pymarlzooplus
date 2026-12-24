from __future__ import annotations

import argparse
import subprocess
import sys
from importlib import import_module
from time import sleep

from tests.helpers.environment_configs import (
    pettingzoo_fully_coop_partial_obs_env_keys,
    pettingzoo_non_fully_coop_env_atari_keys,
)


def run_autorom_with_auto_yes(*, all_games: bool = False) -> int:
    """Install Atari ROMs and check that PettingZoo can load each required game.

    AutoROM 0.6.1 can report a download or archive error and still exit with
    status zero. Retry failed installations and missing ROMs up to three times.
    Keep the installer output in the job log and bound each download separately.

    Args:
        all_games: Include the additional Atari games in the environment API
            suite. The observation audit only needs Entombed and Space Invaders.

    Returns:
        int: Zero after verification or one when all attempts fail.

    Raises:
        ImportError: A required emulator or PettingZoo module is unavailable.
    """
    games = list(pettingzoo_fully_coop_partial_obs_env_keys)
    if all_games:
        games.extend(pettingzoo_non_fully_coop_env_atari_keys)

    for attempt, delay in enumerate((0, 5, 10, 20), start=1):
        if delay:
            print(f"Retrying Atari ROM installation in {delay} seconds.", flush=True)
            sleep(delay)
        try:
            subprocess.run(["AutoROM", "--accept-license"], check=True, timeout=30)
            # PettingZoo loads the ROM in the constructor. This checks the same
            # search paths and shared ROMs as the tests without opening a display.
            for game in games:
                import_module(f"pettingzoo.atari.{game}").parallel_env().close()
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"Atari ROM installation attempt {attempt} failed: {error}", file=sys.stderr)
            continue
        print(f"Verified Atari ROMs for {len(games)} PettingZoo environments.")
        return 0

    print("Atari ROM installation failed after three retries.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install and verify Atari ROMs for CI.")
    parser.add_argument("--all-games", action="store_true", help="Check all Atari API cases.")
    raise SystemExit(run_autorom_with_auto_yes(all_games=parser.parse_args().all_games))
