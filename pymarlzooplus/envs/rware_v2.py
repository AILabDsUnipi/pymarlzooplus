from __future__ import annotations

from enum import Enum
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
            Each observed message is a snapshot private to this observer.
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
        for sensor in observation["sensors"]:
            if self.msg_bits == 0:
                # The v2 space omits this key, but the emitter includes None.
                sensor.pop("local_message", None)
            elif sensor["has_agent"][0]:
                # RWARE returns a live array that the next step overwrites
                # in place. Vacant cells already have a fresh list of zeros.
                sensor["local_message"] = sensor["local_message"].copy()
        return observation


class ImageWarehouse(Warehouse):
    """Align the optional heading and load layers with RWARE v2 occupancy.

    Args:
        *args: Native Warehouse layout and robot settings.
        **kwargs: Native image or image-dictionary options. The external
            simulator still owns movement, rewards and non-image features.

    Attributes:
        global_image_layers: Channel order of the current full-map snapshot.
    """

    global_image_layers: Tuple[Enum, ...] = ()

    def _recalc_grid(self) -> None:
        """Invalidate the previous snapshot on every reset and joint step.

        Returns:
            None. The native simulator updates occupancy before observation.
        """
        super()._recalc_grid()
        self.global_image = None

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
            pad_to_shape: Target (rows, columns) or (channels, rows, columns)
                for centered zero padding. Odd padding adds the extra cell last.

        Returns:
            Float32 array indexed by layer, row and column. The same request
            can reuse the snapshot until the next reset or step.

        Raises:
            ValueError: The requested shape is invalid or would crop the grid.
        """
        return warehouse_global_image(self, image_layers, recompute, pad_to_shape)
