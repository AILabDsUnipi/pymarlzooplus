from __future__ import annotations

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from rware.warehouse import Warehouse as ExternalWarehouse

    from pymarlzooplus.envs.robotics_warehouse_v1.rware_v1.warehouse import Warehouse


def prepare_delivery(environment: Union[Warehouse, ExternalWarehouse]) -> int:
    """Place a requested shelf and its carrier one forward step before a goal.

    Args:
        environment: Freshly reset one-robot RWARE v1 or v2 simulator with
            at least one request. The caller retains ownership.

    Returns:
        The ID of the shelf to deliver. Only the carrying state, pose and
        occupancy grid are set up. The next native step moves the robot,
        computes the reward and selects a replacement from the remaining shelves.
    """
    shelf = environment.request_queue[0]
    agent = environment.agents[0]
    goal_x, goal_y = environment.goals[0]
    agent.x = shelf.x = goal_x
    agent.y = shelf.y = goal_y - 1
    # The two versions have distinct Direction enums with the same names.
    agent.dir = type(agent.dir).DOWN
    agent.carrying_shelf = shelf
    environment._recalc_grid()
    return int(shelf.id)
