from __future__ import annotations

from typing import Any, Dict

import numpy as np
from rware.warehouse import Agent, Warehouse


class DictionaryWarehouse(Warehouse):
    """Match RWARE v2 dictionary values to the space checked by Gymnasium.

    Args:
        *args: Native Warehouse layout and robot settings.
        **kwargs: RWARE arguments with ObservationType.DICT selected. Native
            movement, request handling and sensor ordering stay unchanged.
    """

    def _get_default_obs(self, agent: Agent) -> Dict[str, Any]:
        """Repair a fresh dictionary before the passive checker or flattening.

        Args:
            agent: Robot whose own location and local sensors are requested.

        Returns:
            Native self and sensor records with exactly the declared keys.
            Normalized coordinates retain their float32 fractions in (x, y)
            order. Grid coordinates retain the native integer encoding.
        """
        observation = super()._get_default_obs(agent)
        if self.normalised_coordinates:
            # RWARE 2.0.0 casts even normalized positions to int32. Recover
            # them from this robot before the fractions disappear from the
            # policy input. The flattened backend uses these same divisors.
            rows, columns = self.grid_size
            observation["self"]["location"] = np.array(
                [agent.x / (columns - 1), agent.y / (rows - 1)],
                dtype=np.float32,
            )
        if self.msg_bits == 0:
            # With no message channel the v2 Dict space omits local_message,
            # but the released emitter includes it with value None. Gymnasium
            # compares the keys before an outer wrapper can flatten them.
            for sensor in observation["sensors"]:
                sensor.pop("local_message", None)
        return observation
