from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pymarlzooplus.utils.updet.updet_layouts_utils import Layout


class VectorTokens(nn.Module):
    """Gather local records with precomputed role-specific indices on the model device.

    Args:
        layouts: One list per agent, starting with the observer's own record.
        width: Padded local observation width.
        embedding: Transformer token width.

    Index, visibility and coordinate buffers are derived from the scenario at construction.
    Only the learned feature projection and type embeddings belong to the checkpoint.
    """

    def __init__(self, layouts: List[Layout], width: int, embedding: int) -> None:
        """Compile the static observation layout so no Python loop runs during an unroll.

        Args:
            layouts: Local entity records for every observer role.
            width: Number of input features in a padded row.
            embedding: Output features per token.
        """
        super().__init__()
        self.agents = len(layouts)
        self.slots = max(map(len, layouts))
        size = max(len(entity.fields) for row in layouts for entity in row)
        kinds = list(dict.fromkeys(entity.kind for row in layouts for entity in row))

        # The final column of a padded input is a constant zero. Missing features never
        # gather a real value, even if the simulator's right padding contains garbage.
        indices = torch.full((self.agents, self.slots, size), width, dtype=torch.long)
        types = torch.zeros(self.agents, self.slots, dtype=torch.long)
        offsets = torch.zeros(self.agents, self.slots, 2)
        rules = {
            rule: torch.zeros_like(types, dtype=torch.bool)
            for rule in ("always", "present", "position", "nonempty")
        }
        for i, row in enumerate(layouts):
            for j, entity in enumerate(row):
                indices[i, j, : len(entity.fields)] = torch.tensor(entity.fields, dtype=torch.long)
                types[i, j] = kinds.index(entity.kind)
                offsets[i, j] = torch.tensor(entity.offset)
                rules[entity.visibility][i, j] = True

        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("types", types, persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)
        for rule, mask in rules.items():
            self.register_buffer(rule, mask, persistent=False)
        self.project = nn.Linear(size + 2, embedding)
        self.kind = nn.Embedding(len(kinds), embedding)

    def forward(self, inputs: Tensor) -> Tuple[Tensor, Tensor]:
        """Embed just the observations that belong to each flattened batch/agent row.

        Args:
            inputs: Floating tensor of shape (batch * agents, 1, observation width).

        Returns:
            Learned tokens (batch * agents, slots, embedding) and a boolean key mask
            (batch * agents, slots). Self is always visible, including on padded timesteps.
        """
        rows = inputs.reshape(-1, self.agents, 1, inputs.size(-1))
        batch = rows.size(0)
        # Gather on the last dimension only. The agent axis selects a role's offsets
        # and cannot be used to address any other agent's observations.
        source = F.pad(rows, (0, 1)).expand(-1, -1, self.slots, -1)
        fields = source.gather(-1, self.indices.expand(batch, -1, -1, -1))
        valid = (
            self.always
            | (self.present & (fields[..., 0] > 0))
            | (self.position & (fields[..., :2] >= 0).all(dim=-1))
            | (self.nonempty & (fields != 0).any(dim=-1))
        )
        # Remove missing records before the projection as well as before attention.
        # This keeps unused fields out of weight gradients even when they contain NaNs.
        fields = fields.masked_fill(~valid.unsqueeze(-1), 0)
        features = torch.cat((fields, self.offsets.expand(batch, -1, -1, -1)), dim=-1)
        tokens = self.project(features) + self.kind(self.types)
        return tokens.flatten(0, 1), valid.flatten(0, 1)


class ObservationTokens(nn.Module):
    """Project a whole image or opaque observation, plus optional local object boxes.

    Args:
        width: CNN output width or local feature vector width.
        embedding: Shared width for the context token and object tokens.
        objects: Type names in the exact order used by the local image detector.
    """

    def __init__(self, width: int, embedding: int, objects: Tuple[str, ...]) -> None:
        """Initialize projections before optimizer construction and target copying.

        Args:
            width: Size of each encoded observation.
            embedding: Output features per token.
            objects: Empty for environments without a visual entity layout.
        """
        super().__init__()
        self.context = nn.Linear(width, embedding)
        if objects:
            kinds = list(dict.fromkeys(objects))
            types = torch.tensor([kinds.index(name) for name in objects])
            self.register_buffer("types", types, persistent=False)
            self.kind = nn.Embedding(len(kinds), embedding)
            self.box = nn.Linear(5, embedding)
        self.has_objects = bool(objects)

    def forward(self, inputs: Tensor, boxes: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """Combine local context with optional quantized object descriptors.

        Args:
            inputs: Floating features (batch * agents, 1, width), encoded once per frame.
            boxes: Optional uint8 tensor (batch * agents, objects, 5) from the same frame.

        Returns:
            Tokens and boolean visibility in observer-major order. Missing objects never
            contribute to the context or the updated memory.
        """
        context = self.context(inputs)
        valid = context.new_ones(context.shape[:2], dtype=torch.bool)
        if not self.has_objects:
            return context, valid
        if boxes is None or boxes.shape[1:] != (self.types.numel(), 5):
            raise ValueError("UPDeT needs the local object boxes for this PettingZoo task")
        boxes = boxes.to(device=context.device)
        visible = boxes[..., 4] > 0
        features = boxes.masked_fill(~visible.unsqueeze(-1), 0).to(context.dtype) / 255
        objects = self.box(features) + self.kind(self.types)
        return torch.cat((context, objects), dim=1), torch.cat((valid, visible), dim=1)
