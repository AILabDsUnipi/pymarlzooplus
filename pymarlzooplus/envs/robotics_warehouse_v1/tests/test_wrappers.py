from __future__ import annotations

import pytest

from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import (
    RewardType,
    Warehouse,
)


@pytest.fixture
def env_single_agent() -> Warehouse:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        Warehouse: Warehouse fixture configured for the following movement, delivery, or
            wrapper assertions.
    """
    env = Warehouse(3, 8, 3, 1, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


@pytest.fixture
def env_double_agent() -> Warehouse:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        Warehouse: Warehouse fixture configured for the following movement, delivery, or
            wrapper assertions.
    """
    env = Warehouse(3, 8, 3, 2, 0, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env


@pytest.fixture
def env_double_agent_with_msg() -> Warehouse:
    """Create the controlled environment fixture used to isolate the following layout, movement, or
    reward checks.

    Returns:
        Warehouse: Warehouse fixture configured for the following movement, delivery, or
            wrapper assertions.
    """
    env = Warehouse(3, 8, 3, 2, 2, 1, 5, None, None, RewardType.GLOBAL)
    env.reset()
    return env
