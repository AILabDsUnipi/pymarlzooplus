from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import numpy as np
from rware.warehouse import Agent, ImageLayer, Warehouse

from pymarlzooplus.utils.environments.warehouse import (
    warehouse_agent_image,
    warehouse_global_image,
)

if TYPE_CHECKING:
    from numpy import ndarray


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


class ImageWarehouse(Warehouse):
    """Align the optional heading and load layers with RWARE v2 occupancy.

    Args:
        *args: Native Warehouse layout and robot settings.
        **kwargs: Native image or image-dictionary options. The external
            simulator still owns movement, rewards and non-image features.
    """

    def _make_img_obs(self, agent: Agent) -> ndarray:
        """Crop the warehouse layers around one robot after updating the grid.

        Args:
            agent: Observer in native robot order, starting with robot one.

        Returns:
            Float32 channels in the configured order, optionally rotated to
            the observer's heading. Robot position, direction and load coincide.
        """
        return warehouse_agent_image(self, agent)

    def get_global_image(
        self,
        image_layers: Sequence[ImageLayer] = (ImageLayer.SHELVES, ImageLayer.GOALS),
        recompute: bool = False,
        pad_to_shape: Optional[Tuple[int, ...]] = None,
    ) -> ndarray:
        """Read a full warehouse image without local cropping or rotation.

        Args:
            image_layers: Ordered channels to render.
            recompute: Refresh the stored image even if a snapshot exists.
            pad_to_shape: Optional target dimensions for centered zero padding.

        Returns:
            Float32 array indexed by layer, row and column.
        """
        return warehouse_global_image(self, image_layers, recompute, pad_to_shape)
