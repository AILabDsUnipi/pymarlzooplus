# Code based on:
# https://github.com/AnujMahajanOxf/MAVEN/blob/master/maven_code/src/modules/bandits/reinforce_hierarchial.py


from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pymarlzooplus.components.optimizers import OptimizerSettings, build_optimizer
from pymarlzooplus.utils.learning.checkpoint_utils import load_states
from pymarlzooplus.utils.media.image_encoder_utils import TrainableImageEncoder
from pymarlzooplus.utils.runtime.config_utils import validate_maven_bandit_log_prob_mode
from pymarlzooplus.utils.torch_utils import preserve_optimizer_bindings, to_cuda

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.utils.logger_utils import Logger


# Max entropy Z agent
class mavenExplorer:
    """State-conditioned latent bandit selecting an exploration skill for each episode.

    Args:
        scheme: Rollout schema, including the compact pixel shape used by bandit history.
        groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
            number of cooperating agents. Accepted for interface compatibility; this
            implementation does not read it directly.
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        episode_limit (int): Maximum number of environment transitions before the episode is
            truncated. Accepted for interface compatibility; this implementation does not
            read it directly.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
    """

    def __init__(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        args: SimpleNamespace,
        episode_limit: int,
        logger: Logger,
    ) -> None:
        """Validate replay scoring and initialize the skill policy and its history.

        Args:
            scheme: Rollout schema with state and compact image dimensions.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents. Accepted for interface compatibility; this
                implementation does not read it directly.
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            episode_limit (int): Maximum number of environment transitions before the episode is
                truncated. Accepted for interface compatibility; this implementation does not
                read it directly.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.

        Returns:
            None. The active configuration selects scoring even on checkpoint resume.

        Raises:
            AssertionError: The bandit log-probability mode is unknown.
            ValueError: The auxiliary optimizer settings are invalid.
        """
        validate_maven_bandit_log_prob_mode(args.bandit_log_prob_mode)
        self._use_bandit_logits: bool = args.bandit_log_prob_mode == "logits"
        self.args = args
        self.lr = args.lr

        self.policy = mavenLatentPolicy(args)
        self.optimizer = build_optimizer(
            args.aux_optimizer,
            self.policy.parameters(),
            OptimizerSettings(lr=self.lr),
        )

        # Scaling factor for entropy, it would roughly be similar to MI scaling
        self.entropy_scaling = args.bandit_entropy_coef

        self.buffer = deque(maxlen=self.args.bandit_buffer_size)
        # Pixel replay can omit the border restored by the CNN.
        shape = scheme["state"]["vshape"]
        if scheme["obs"].get("image_layout") == "pixels":
            shape = (args.n_agents, *scheme["obs"]["storage_shape"])
        self.state_shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.logger = logger

    def sample(self, state: Tensor) -> Tensor:
        """Draw one shared skill per episode on the policy's device.

        Both runners write the sample directly into the rollout batch. Keeping it
        on the policy device avoids a round trip through CPU memory on CUDA.
        After collection, train() makes independent CPU copies for bandit history.

        Args:
            state (Tensor): Initial global states, one per episode.

        Returns:
            Tensor: One-hot skills of shape (batch, num_latent_skills) on the
                same device as the policy probabilities.
        """
        probs = self.policy(state)
        m = torch.distributions.one_hot_categorical.OneHotCategorical(probs)
        return m.sample()

    def train(
        self, states: Tensor, actions: Tensor, returns: Union[Tensor, Sequence[float]], t: int
    ) -> None:
        r"""Store completed episode returns and optimize the latent bandit on sampled history.

        Both modes use the released objective for replayed skills.

        .. math::

            L_z=-\sum_b R_b\log p_\theta(z_b\mid s_b)+c\sum_b\log p_\theta(z_b\mid s_b)

        R is the episodic return and c is bandit_entropy_coef. The regularizer
        uses the sampled log probability. Distribution entropy is logged separately
        from the last minibatch. Training and ordinary evaluation still sample
        skills from the softmax policy. Uniform evaluation bypasses the bandit.

        Args:
            states: Initial global states with one vector or set of images per episode.
            actions: One-hot skills of shape (episodes, num_latent_skills).
            returns: Undiscounted returns in the same episode order.
            t: Training environment step for entropy logging.

        Returns:
            None: Adds independent CPU snapshots and updates the policy on its device.
        """

        # A row can be a view into an entire rollout. Own only the initial
        # features on the CPU and release the rollout and its graph immediately.
        for state, skill, reward in zip(states, actions, returns):
            value = torch.as_tensor(reward, dtype=torch.float).detach().reshape(())
            self.buffer.append(
                (
                    state.detach().to(device="cpu", copy=True),
                    skill.detach().to(device="cpu", copy=True),
                    value.to(device="cpu", copy=True),
                )
            )

        for _ in range(self.args.bandit_update_epochs):
            idxs = np.random.randint(0, len(self.buffer), size=self.args.bandit_batch_size)
            batch_elems = [self.buffer[i] for i in idxs]
            states_ = to_cuda(torch.stack([x[0] for x in batch_elems]), states.device)
            actions_ = to_cuda(torch.stack([x[1] for x in batch_elems]), states.device)
            returns_ = to_cuda(torch.stack([x[2] for x in batch_elems]), states.device)

            # A skill drawn by an earlier policy can now be very unlikely.
            # The released reinforce_hierarchial.py passes probabilities to
            # OneHotCategorical. PyTorch clamps them to [eps, 1 - eps] before
            # taking logs, so a selected probability outside that range loses
            # its gradient even if the replayed return is large.
            #
            # With logits, log p(z) = score[z] - logsumexp(scores).
            # Its derivative with respect to the scores is one_hot(z) - p, even
            # when p(z) underflows. Both loss terms below use this same log p(z).
            output = self.policy(states_, return_logits=self._use_bandit_logits)
            if self._use_bandit_logits:
                distribution = torch.distributions.OneHotCategorical(logits=output)
            else:
                distribution = torch.distributions.OneHotCategorical(probs=output)
            log_probs = distribution.log_prob(to_cuda(actions_, output.device))
            self.optimizer.zero_grad()
            # One log probability and return per sampled episode, each shape (M,).
            policy_loss = (
                -torch.dot(log_probs, returns_)
                + self.entropy_scaling * log_probs.sum()
            )
            policy_loss.backward()
            self.optimizer.step()

        mean_entropy = distribution.entropy().mean()
        self.logger.log_stat("explorer_entropy", mean_entropy.item(), t)

    def cuda(self) -> None:
        """Move the explorer's networks to CUDA.

        Returns:
            None: Optimizers and gradient clipping retain the live parameters.
        """
        with preserve_optimizer_bindings([self.policy], [self.optimizer]):
            to_cuda(self.policy)

    def save_models(self, path: str) -> None:
        """Persist the selector and, with replay enabled, its ordered training history.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        torch.save(self.policy.state_dict(), "{}/explorer_policy.th".format(path))
        torch.save(self.optimizer.state_dict(), "{}/explorer_optim.th".format(path))
        if self.args.save_replay_buffer:
            # A standalone explorer round trip must reproduce NumPy bandit draws.
            # On a full resume the replay archive restores the process snapshot
            # last, after all model and explorer construction has finished.
            algorithm, keys, position, cached, gaussian = np.random.get_state()
            torch.save(
                {
                    "capacity": self.buffer.maxlen,
                    "history": list(self.buffer),
                    "rng": (algorithm, keys.tolist(), position, cached, gaussian),
                },
                Path(path) / "bandit_replay.th",
            )

    def load_models(self, path: str) -> None:
        """Restore the selector and its sampling state for a full training resume.

        Args:
            path (str): Filesystem path used to load or save the requested configuration, model,
                image, or result data.

        Returns:
            None: Restores policy and optimizer history at the current rate. Evaluation
            and model-only loads leave no historical training samples in the selector.

        Raises:
            ValueError: The saved bandit capacity or sample layout is incompatible.
            FileNotFoundError: A full training resume lacks the bandit checkpoint.
        """
        load_states(
            path,
            {"explorer_policy.th": self.policy, "explorer_optim.th": self.optimizer},
        )

        self.buffer.clear()
        if self.args.save_replay_buffer and not (
            self.args.evaluate or self.args.save_replay or self.args.save_video
        ):
            saved = torch.load(
                Path(path) / "bandit_replay.th", map_location="cpu", weights_only=True
            )
            history = saved["history"]
            if saved["capacity"] != self.buffer.maxlen or len(history) > self.buffer.maxlen:
                raise ValueError("Incompatible MAVEN bandit capacity")
            for state, skill, reward in history:
                if (
                    skill.shape != (self.args.num_latent_skills,)
                    or reward.ndim != 0
                    or state.shape != self.state_shape
                ):
                    raise ValueError("Incompatible MAVEN bandit sample layout")
            algorithm, keys, position, cached, gaussian = saved["rng"]
            np.random.set_state(
                (algorithm, np.asarray(keys, dtype=np.uint32), position, cached, gaussian)
            )
            self.buffer.extend(history)


# Categorical policy for discrete z
class mavenLatentPolicy(nn.Module):
    """Categorical latent policy mapping initial state features to skill probabilities.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
    """

    def __init__(self, args: SimpleNamespace) -> None:
        """Initialize the configured dimensions, networks, and component state.

        Categorical latent policy mapping initial state features to skill probabilities.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.

        Returns:
            None: Initializes the instance in place.
        """
        super(mavenLatentPolicy, self).__init__()
        self.args = args
        self.is_image = isinstance(args.state_shape, tuple) and len(args.state_shape) == 4
        self.state_dim = (
            args.state_shape[0] * args.cnn_features_dim
            if self.is_image
            else int(np.prod(args.state_shape))
        )
        if self.is_image:
            self.cnn = TrainableImageEncoder((args.state_shape[1:], 0), args)
        self.affine1 = to_cuda(nn.Linear(self.state_dim, 128), args.device)
        self.affine2 = to_cuda(nn.Linear(128, args.num_latent_skills), args.device)

    def forward(self, x: Tensor, *, return_logits: bool = False) -> Tensor:
        """Score every skill for each initial state using the same policy parameters.

        Args:
            x: Batched initial state vectors or per-agent images.
            return_logits: Return raw scores for stable replay scoring. The
                default keeps the probability output used for skill sampling.

        Returns:
            Differentiable logits or probabilities of shape (batch, num_latent_skills)
            on the policy device.
        """
        if self.is_image:
            x = self.cnn(x).flatten(start_dim=-2)
        x = to_cuda(x.reshape(-1, self.state_dim), self.affine1.weight.device)
        x = self.affine1(x)
        x = F.relu(x)
        action_scores = self.affine2(x)
        return action_scores if return_logits else F.softmax(action_scores, dim=1)
