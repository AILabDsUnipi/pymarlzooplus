# code adapted from https://github.com/AnujMahajanOxf/MAVEN


from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th
import torch.nn as nn

from pymarlzooplus.utils.learning.rl_utils import recurrent_step_mask
from pymarlzooplus.utils.media.image_encoder_utils import IndexedFrames, TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import (
    validate_happo_image_state,
    validate_happo_input,
    validate_happo_networks,
)
from pymarlzooplus.utils.torch_utils import init, init_gru, masked_gru

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch


class happoCritic(nn.Module):
    """HAPPO centralized value network with optional masked recurrent state and feature
    normalization.

    Args:
        scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
            shape, dtype, optional agent group, and whether it is constant within an
            episode.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, scheme: Dict[str, Dict[str, Any]], args: SimpleNamespace) -> None:
        """Construct the layers and configuration for this network.

        HAPPO centralized value network with optional masked recurrent state and feature
        normalization.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: Inconsistent network settings, a normalized scalar
                state or local observations appended to raw images.
        """
        super(happoCritic, self).__init__()
        validate_happo_networks(args)

        self.args = args
        self.algo_name = args.name
        self.n_actions = args.n_actions
        self.n_agents = 1
        self.real_n_agents = args.n_agents
        self.state_dim = None
        self.is_image = False
        self.use_rnn_critic = args.use_rnn_critic
        self.use_orthogonal_init_rnn_critic = args.use_orthogonal_init_rnn_critic
        self.use_feature_normalization_critic = args.use_feature_normalization_critic
        self.cnn_features_dim = args.cnn_features_dim

        input_shape, n_extra_feat = self._get_input_shape(scheme)
        self.output_type = "v"
        if isinstance(input_shape, np.int64) or isinstance(input_shape, int):  # Vector input
            self.state_dim = input_shape
        elif (
            isinstance(input_shape, tuple)
            and (len(input_shape[0]) == 4)
            and (input_shape[0][1] == 3)
        ):  # Image input
            self.state_dim = (self.cnn_features_dim * input_shape[0][0]) + input_shape[
                1
            ]  # multiply with n_agents
        else:
            raise ValueError(f"Invalid 'input_shape': {input_shape}")

        if self.is_image is True:
            self.cnn = TrainableImageEncoder([input_shape[0][1:]], args)

        if self.is_image is False and self.use_feature_normalization_critic is True:
            # _build_inputs normalizes state before appending local observations.
            # Those later columns cannot prevent a scalar state from disappearing.
            state_width = self.state_dim - n_extra_feat
            validate_happo_input(state_width, critic=True)
            self.feature_norm = nn.LayerNorm(state_width)

        weight_init = (
            nn.init.orthogonal_
            if self.use_orthogonal_init_rnn_critic
            else nn.init.xavier_uniform_
        )
        initialize = partial(init, weight_init=weight_init, gain=nn.init.calculate_gain("relu"))

        # MLP layers
        self.fc1 = nn.Sequential(
            initialize(nn.Linear(self.state_dim, args.hidden_dim)),
            nn.ReLU(),
            nn.LayerNorm(args.hidden_dim),
        )
        if self.is_image is False:
            self.fc2 = nn.Sequential(
                initialize(nn.Linear(args.hidden_dim, args.hidden_dim)),
                nn.ReLU(),
                nn.LayerNorm(args.hidden_dim),
            )

        # RNN layer
        self.hidden_states = None
        if self.use_rnn_critic is True:
            self.rnn = nn.GRU(args.hidden_dim, args.hidden_dim, num_layers=1)
            init_gru(self.rnn, weight_init)
            self.after_rnn_norm = nn.LayerNorm(args.hidden_dim)

        # PKU-MARL/TRPO-PPO-in-MARL's Critic uses the default unit gain in
        # algorithms/utils/util.py for v_out. Only the hidden layers feed a
        # ReLU. Applying their gain here scales every initial value by sqrt(2)
        # for the same weights, including those used for GAE and clipping.
        # Both the orthogonal and Xavier variants start with zero bias.
        self.v_out = init(nn.Linear(args.hidden_dim, 1), weight_init=weight_init)

    def init_hidden(self, batch_size: int) -> None:
        """Initialize recurrent state on the critic's parameter device and dtype.

        Args:
            batch_size (int): Number of episodes, samples, or recurrent chunks in the selected
                batch.

        Returns:
            None. Expand a single zero state to (batch, 1, hidden_dim).
        """
        initial = self.fc1[0].weight.new_zeros((1, 1, self.args.hidden_dim))
        self.hidden_states = initial.expand(batch_size, 1, -1)

    def forward(
        self,
        batch: Union[EpisodeBatch, Dict[str, Any]],
        t: Optional[int] = None,
        hidden_states: Optional[Tensor] = None,
        masks: Optional[Tensor] = None,
        boundaries: Optional[Tuple[int, ...]] = None,
    ) -> List[Tensor]:
        """Evaluate centralized values with optional recurrent state and boundary masks.

        Return [values, next_hidden_state] for recurrent critics or [values] otherwise. Training
        chunks supply their initial hidden state and masks. Collection evaluates one
        timestep at a time, keeping history through the action that ends an
        episode. Indexed image rows retain the source agent order even
        when the encoder processes fewer than one joint state's worth of frames.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.
            hidden_states (Optional[Tensor]): Recurrent state at the beginning of the step or
                chunk. The controller supplies batch/agent axes and the network uses hidden_dim
                features. Defaults to ``None``.
            masks (Optional[Tensor]): Validity or recurrent-boundary indicators. Zero entries
                suppress padded transitions or reset the corresponding hidden state. Defaults to
                ``None``.
            boundaries: GRU slice endpoints shared with the actor when processing
                the same chunks. If omitted, sequence calls derive them from masks.

        Returns:
            List[Tensor]: Value estimates followed by the updated critic hidden state when
                recurrent critic inference is enabled; feed-forward mode returns only values.
        """
        inputs, bs, max_t = self._build_inputs(batch, t=t)
        if self.is_image:
            # One independent critic consumes every agent's features in team order.
            # Combine the agent axis after the CNN, so a frame limit can split it.
            features = self.cnn(inputs[0])
            inputs[0] = features.reshape(bs, max_t, 1, self.real_n_agents * self.cnn_features_dim)
            x = self.fc1(th.cat(inputs, dim=-1))
        else:
            x = self.fc2(self.fc1(inputs))

        if self.use_rnn_critic is True:
            if masks is None:
                assert t is not None
                masks = recurrent_step_mask(batch["terminated"], t)
                assert len(x.shape) == 4 and x.shape[1] == x.shape[2] == 1, f"x: {x}"

            # Training chunks also carry singleton time/agent axes. Flatten those axes
            # before either GRU path, including a one-step chunk with explicit masks.
            x = x.reshape(-1, x.size(-1))

            if x.size(0) == hidden_states.size(0):  # Used in inference
                x, h = self.rnn(
                    x.unsqueeze(0),
                    (hidden_states * masks.repeat(1, 1).unsqueeze(-1)).transpose(0, 1).contiguous(),
                )
                x = x.squeeze(0)
                h = h.transpose(0, 1)
            else:  # Used in training
                sequences = hidden_states.size(0)
                x, h = masked_gru(
                    self.rnn,
                    x.view(-1, sequences, x.size(1)),
                    hidden_states,
                    masks.view(-1, sequences),
                    boundaries,
                )
                x = x.reshape(-1, x.size(-1))

            x = self.after_rnn_norm(x)

        # The scalar head emits one value per flattened rollout/chunk position.
        # Hidden states remain separate so the next recurrent call can preserve
        # history without adding a time dimension to the value regression.
        values = self.v_out(x.reshape(-1, x.size(-1)))

        if self.use_rnn_critic is True:
            return [values, h]
        else:
            return [values]

    def _build_inputs(
        self, batch: Union[EpisodeBatch, Dict[str, Any]], t: Optional[int] = None
    ) -> Tuple[Union[Tensor, List[Union[Tensor, IndexedFrames]]], int, int]:
        """Build centralized state features, optional observations, and shifted previous actions.

        Image states remain separate until CNN encoding in forward. An indexed
        minibatch already carries the time positions selected by the learner.

        Args:
            batch (Union[EpisodeBatch, Dict[str, Any]]): Sampled episode fields with batch,
                time, agent, and feature axes; the final observation is reserved for
                bootstrapping.
            t (Optional[int]): Timestep within the episode or step counter used by the
                containing operation; None selects the complete sequence where supported.
                Defaults to ``None``.

        Returns:
            Critic inputs, batch size and number of selected time positions.
        """
        bs = batch["batch_size"]
        max_t = batch["max_seq_length"] if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)

        if self.is_image is False:
            if self.use_feature_normalization_critic is True:
                inputs = self.feature_norm(batch["state"][:, ts])
            else:
                inputs = batch["state"][:, ts]
            inputs = [inputs.unsqueeze(2).repeat(1, 1, self.n_agents, 1)]
        elif isinstance(batch["state"], IndexedFrames):
            inputs = [batch["state"]]
        else:
            inputs = [batch["state"][:, ts]]

        # individual observations
        assert not (self.args.obs_individual_obs is True and self.is_image is True), (
            "In case of state image, obs_individual_obs is not supported."
        )
        if self.args.obs_individual_obs:
            observations = batch["team_obs"] if isinstance(batch, dict) else batch["obs"]
            inputs.append(observations[:, ts].reshape(bs, max_t, -1).unsqueeze(2))

        # last actions
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(
                    th.zeros_like(batch["actions_onehot"][:, 0:1])
                    .view(bs, max_t, 1, -1)
                    .repeat(1, 1, self.n_agents, 1)
                )
            elif isinstance(t, int):
                inputs.append(
                    batch["actions_onehot"][:, slice(t - 1, t)]
                    .view(bs, max_t, 1, -1)
                    .repeat(1, 1, self.n_agents, 1)
                )
            else:
                last_actions = th.cat(
                    [
                        th.zeros_like(batch["actions_onehot"][:, 0:1]),
                        batch["actions_onehot"][:, :-1],
                    ],
                    dim=1,
                )
                last_actions = last_actions.view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
                inputs.append(last_actions)

        if self.is_image is False:
            inputs = th.cat(inputs, dim=-1)
        else:
            if len(inputs) > 2:
                inputs[1] = th.cat(inputs[1:], dim=-1)
                del inputs[2]
                assert len(inputs) == 2, "length of inputs: {}".format(len(inputs))
        return inputs, bs, max_t

    def _get_input_shape(
        self,
        scheme: Dict[str, Dict[str, Any]],
    ) -> Tuple[Union[int, Tuple[Tuple[int, ...], int]], int]:
        """Resolve the critic input layout before allocating its projection.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.

        Returns:
            The full vector width or a pair of team image shape and extra width,
            followed by the number of appended scalar features. Image inputs
            set is_image so the constructor creates the team's CNN.

        Raises:
            AssertionError: Local observations cannot be appended to raw images.
        """

        n_extra_feat = 0

        # vector-state
        input_shape = scheme["state"]["vshape"]
        if isinstance(input_shape, int):
            # observations
            if self.args.obs_individual_obs:
                n_extra_feat += scheme["obs"]["vshape"] * self.real_n_agents
            # last actions
            if self.args.obs_last_action:
                n_extra_feat += scheme["actions_onehot"]["vshape"][0] * self.real_n_agents
            input_shape += n_extra_feat
        # image-state
        elif isinstance(input_shape, tuple):
            validate_happo_image_state(self.args.obs_individual_obs)
            self.is_image = True
            if self.args.obs_last_action:
                n_extra_feat += scheme["actions_onehot"]["vshape"][0] * self.real_n_agents
            input_shape = (input_shape, n_extra_feat)

        return input_shape, n_extra_feat
