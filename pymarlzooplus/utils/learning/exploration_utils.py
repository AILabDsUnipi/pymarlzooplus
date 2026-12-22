from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Type, Union

import torch as th

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.buffers.per_buffer import PrioritizedReplayBuffer
    from pymarlzooplus.components.buffers.regular_buffer import (
        EpisodeBatch,
        ReplayBuffer,
    )
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.modules.explorers.ices_explorer import icesExplorer
    from pymarlzooplus.modules.explorers.maven_explorer import mavenExplorer


class ExplorerHooks:
    """Expose collection/learning stages without changing the public explorer APIs.

    Args:
        explorer (Optional[Union[mavenExplorer, eoiExplorer, icesExplorer]]): Shared
            explorer owned by the experiment, or None for the no-op adapter.

    Attributes:
        explorer: The same instance used by the runner/learner. Hooks do not own
            checkpoints, device placement, or the lifetime of this object.
    """

    def __init__(
        self, explorer: Optional[Union[mavenExplorer, eoiExplorer, icesExplorer]] = None
    ) -> None:
        """Retain the optional explorer without creating or copying model state.

        Args:
            explorer: External explorer selected by the experiment configuration.

        Returns:
            None: Initializes the shared explorer reference.
        """
        self.explorer = explorer

    def episode_start(
        self,
        batch: EpisodeBatch,
        *,
        uniform_skills: bool = False,
    ) -> Optional[Tensor]:
        """Initialize exploration state for a collection or evaluation pass.

        Args:
            batch: New rollout batch containing the initial state.
            uniform_skills: Request the additional MAVEN evaluation pass.

        Returns:
            None. Specialized hooks may return a latent skill for each episode.

        Raises:
            ValueError: Uniform skills were requested for an explorer other than MAVEN.
        """
        if uniform_skills:
            raise ValueError("Uniform skill evaluation requires MAVEN")
        return None

    def select_actions(
        self,
        actions: Tensor,
        t: int,
        test_mode: bool,
        observations: Dict[str, Any],
        batch: EpisodeBatch,
    ) -> Tensor:
        """Leave controller-selected actions unchanged for the default adapter.

        Args:
            actions (Tensor): Discrete action indices for the active batch/agents.
            t (int): Current timestep within the collected episode.
            test_mode (bool): Whether the runner is collecting evaluation data.
            observations (Dict[str, Any]): Runner pre-transition fields, including
                observations and available actions in the backend's collection form.
            batch: Rollout in which a specialized hook can mark overridden actions.

        Returns:
            Tensor: The original action tensor, without copying or mutation.
        """
        return actions

    def after_collection(self, batch: EpisodeBatch, returns: Sequence[float], t_env: int) -> None:
        """Provide a post-rollout stage before replay insertion; default is a no-op.

        Args:
            batch (EpisodeBatch): Completed rollout with its final observation.
            returns (Sequence[float]): One undiscounted return per collected episode.
            t_env (int): Total training-environment interactions after collection.

        Returns:
            None: The default does not update models or mutate the batch.
        """
        pass

    def before_learning(self, batch: EpisodeBatch) -> None:
        """Provide a stage before replay truncation and the policy update.

        Args:
            batch (EpisodeBatch): Sampled episodes, including padding/final state.

        Returns:
            None: The default leaves the sampled data and explorer unchanged.
        """
        pass

    def after_learning(
        self, buffer: Union[ReplayBuffer, PrioritizedReplayBuffer], t_env: int
    ) -> None:
        """Provide a stage after policy learning and priority updates.

        Args:
            buffer (Union[ReplayBuffer, PrioritizedReplayBuffer]): Replay source
                from which an adapter may independently sample explorer data.
            t_env (int): Training interaction counter used for explorer logging.

        Returns:
            None: The default performs no auxiliary optimizer step.
        """
        pass


class MavenHooks(ExplorerHooks):
    """Sample MAVEN skills once per rollout and train its bandit after collection.

    Args:
        explorer (mavenExplorer): Shared MAVEN skill policy and bandit optimizer.

    Attributes:
        explorer (mavenExplorer): Explorer whose sampled skill conditions the rollout.
    """

    explorer: mavenExplorer

    def episode_start(self, batch: EpisodeBatch, *, uniform_skills: bool = False) -> Tensor:
        """Draw one shared skill per episode and retain it for every agent and step.

        Training and ordinary evaluation sample z from the learned policy
        p(z | s_0). In the authors' ParallelRunner, test_mode controls action
        selection while test_uniform independently controls the skill sampler.
        The additional pass assigns probability 1/K to each of K skills for
        every initial state. Its average return therefore weights the skills
        equally in expectation, even if the bandit rarely picks some of them.
        Both passes use evaluation_epsilon for actions conditional on z.

        Args:
            batch: Rollout batch containing initial states.
            uniform_skills: Whether this is the additional uniform evaluation pass.

        Returns:
            One-hot skills of shape (episodes, num_latent_skills), also saved
            at timestep zero for the controller to read throughout the rollout.
        """
        if uniform_skills:
            # Draw independently with replacement for each worker. Use the
            # rollout device and skip the bandit and any image feature encoder.
            template = batch["noise"][:, 0]
            indices = th.randint(template.size(1), (batch.batch_size, 1), device=template.device)
            noise = th.zeros_like(template).scatter_(1, indices, 1)
        else:
            noise = self.explorer.sample(batch["state"][:, 0])
        batch.update({"noise": noise}, ts=0)
        return noise

    def after_collection(self, batch: EpisodeBatch, returns: Sequence[float], t_env: int) -> None:
        """Update the skill policy using whole-episode returns before replay insertion.

        Args:
            batch (EpisodeBatch): Collected episodes containing initial states/skills.
            returns (Sequence[float]): Undiscounted returns aligned with batch order.
            t_env (int): Training interaction counter passed to explorer logging.

        Returns:
            None: The explorer may update its bandit replay and policy parameters.
        """
        self.explorer.train(batch["state"][:, 0], batch["noise"][:, 0], returns, t_env)


class EoiHooks(ExplorerHooks):
    """Apply EOI exploration during collection and train it before policy learning.

    Args:
        explorer (eoiExplorer): Shared identity/intrinsic-value explorer.

    Attributes:
        explorer (eoiExplorer): Owns EOI action selection and auxiliary optimizers.
    """

    explorer: eoiExplorer

    def select_actions(
        self,
        actions: Tensor,
        t: int,
        test_mode: bool,
        observations: Dict[str, Any],
        batch: EpisodeBatch,
    ) -> Tensor:
        """Allow EOI overrides only during training in exploration mode.

        Args:
            actions (Tensor): Controller action indices for active episodes/agents.
            t (int): Timestep within the current rollout.
            test_mode (bool): Evaluation flag, forwarded without modification.
            observations (Dict[str, Any]): Runner pre-transition data with local
                observations and available-action masks.
            batch: Rollout with override flags only for MAA2C exploration.

        Returns:
            Tensor: Explorer-selected actions with the controller's action layout.
            EOI may replace entries of the supplied action tensor in place.
        """
        if test_mode or self.explorer.mode != "exploration":
            return actions
        if "eoi_override" not in batch.scheme:
            # Off-policy QMIX learns directly from the executed actions.
            return self.explorer.select_actions(actions, t, test_mode, observations)

        # A forced action can coincide with a policy draw. Record the decision
        # itself, since equality of the two integer actions cannot identify it.
        flags = batch["eoi_override"]
        rows = observations.get("worker_ids", slice(None))
        overrides = flags.new_zeros((len(actions), flags.size(2)))
        selected = self.explorer.select_actions(actions, t, test_mode, observations, overrides)
        flags[rows, t, :, 0] = overrides
        return selected

    def before_learning(self, batch: EpisodeBatch) -> None:
        """Train EOI from the sampled transition sequences before policy updates.

        Args:
            batch (EpisodeBatch): Replay batch with the final observation retained.

        Returns:
            None: Updates EOI models through their existing optimizer routine.
        """
        self.explorer.train(batch)


class IcesHooks(ExplorerHooks):
    """Train ICES world models after policy learning and replay-priority updates.

    Args:
        explorer (icesExplorer): Shared world-model and intrinsic-reward explorer.

    Attributes:
        explorer (icesExplorer): Samples its own training data from the same replay.
    """

    explorer: icesExplorer

    def after_learning(
        self, buffer: Union[ReplayBuffer, PrioritizedReplayBuffer], t_env: int
    ) -> None:
        """Run ICES's configured world-model updates using the current replay buffer.

        Args:
            buffer (Union[ReplayBuffer, PrioritizedReplayBuffer]): Source of
                complete episodes; ICES handles either sampling interface.
            t_env (int): Current interaction count used by world-model statistics.

        Returns:
            None: Updates explorer model/optimizer state and its training-phase flag.
        """
        self.explorer.train(buffer, t_env)


REGISTRY: Dict[str, Type[ExplorerHooks]] = {"maven": MavenHooks, "eoi": EoiHooks, "ices": IcesHooks}


def make_explorer_hooks(
    name: Optional[str],
    explorer: Optional[Union[mavenExplorer, eoiExplorer, icesExplorer]],
) -> ExplorerHooks:
    """Choose an adapter without changing an explorer's public training interface.

    Args:
        name (Optional[str]): Configured external explorer name. Unknown/disabled
            names retain the default no-op behavior.
        explorer: Existing explorer matching the selected adapter, or None when
            no external explorer is configured.

    Returns:
        ExplorerHooks: A lightweight adapter sharing the supplied explorer instance.
    """
    return REGISTRY.get(name, ExplorerHooks)(explorer)
