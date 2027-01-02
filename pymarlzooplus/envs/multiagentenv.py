from __future__ import absolute_import, annotations, division, print_function

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor


def checked_discrete_actions(
    actions: Union[int, Sequence[int], ndarray, Tensor],
    n_agents: int,
    width: int,
) -> List[int]:
    """Validate a whole joint action before a simulator starts a transition.

    Args:
        actions: Indices shaped (agents,) or (agents, 1). A single agent
            can also supply a scalar. Integer-valued floats are accepted.
        n_agents: Required number of actions in policy order.
        width: Exclusive upper bound for each zero-based action index.

    Returns:
        A new list of Python integers. The caller's storage is unchanged.

    Raises:
        ValueError: The count is wrong or an entry is malformed, boolean,
            non-integral or outside the action space.
    """
    # MAT-Dec and CommFormer retain a trailing singleton action axis.
    # int(array([i])) is deprecated in NumPy 1.25 and fails in 2.4.
    # NumPy arrays and tensors expose tolist() while ordinary sequences
    # do not. Convert the whole tensor once to avoid a CUDA sync per agent
    # and keep the simulator-only import path independent of PyTorch.
    to_list = getattr(actions, "tolist", None)
    rows = to_list() if callable(to_list) else actions
    if not isinstance(rows, Sequence):
        rows = [rows]
    if len(rows) != n_agents:
        raise ValueError(f"Expected {n_agents} actions, got {len(rows)}")

    indices: List[int] = []
    for agent, value in enumerate(rows):
        if isinstance(value, (tuple, list)) and len(value) == 1:
            value = value[0]
        elif isinstance(value, np.ndarray) and value.shape in ((), (1,)):
            value = value.item()
        if isinstance(value, (float, np.floating)) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"Expected one integer action for agent {agent}")
        index = int(value)
        if not 0 <= index < width:
            raise ValueError(f"Invalid action index for agent {agent}")
        indices.append(index)
    return indices


class MultiAgentEnv(object):
    """Common environment contract for PyMARL runners.

    Implementations expose per-agent observations, centralized state, available-action masks,
    and a team-reward step result. get_env_info supplies the dimensions used to allocate
    EpisodeBatch tensors.
    """

    def __init__(self, *, seed: Optional[int] = None) -> None:
        """Initialize the shared interface and an independent action sampler.

        Args:
            seed: Experiment or worker seed for the discrete sampling helper.
                The simulator keeps its own stream for layouts and dynamics.

        Returns:
            None: Initializes the instance in place.
        """
        self.episode_limit = None
        self.n_agents = None
        self._action_rng: np.random.Generator
        self._seed_actions(seed)

    def _seed_actions(self, seed: Optional[int]) -> None:
        """Initialize the helper on construction or an explicitly seeded reset.

        Args:
            seed: Environment seed, or None for entropy at construction.

        Returns:
            None. A distinct child stream avoids copying the simulator's first
            draws when its own generator is initialized from the same seed.
        """
        child = np.random.SeedSequence(seed).spawn(1)[0]
        self._action_rng = np.random.default_rng(child)

    def sample_actions(self) -> Sequence[Union[int, ndarray]]:
        """Sample one legal discrete action per agent in controller order.

        Returns:
            Joint action sampled uniformly within each agent's actual mask.
            Adapters with continuous actions or changing rosters override this
            method. Learned policies still use their configured action selector.

        Raises:
            ValueError: A live agent has no available action.
        """
        # A common controller width can include many padded slots. Sampling
        # these and relying on step() to repair them biases action zero.
        actions = []
        for index, mask in enumerate(self.get_avail_actions()):
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                raise ValueError(f"No actions available to agent {index}")
            actions.append(int(self._action_rng.choice(legal)))
        return actions

    def _discrete_actions(
        self,
        actions: Union[int, Sequence[int], ndarray, Tensor],
    ) -> List[int]:
        """Read one policy index per agent without changing the runner's storage.

        Args:
            actions: Sequence, NumPy array or tensor shaped (agents,) or
                (agents, 1). A single agent can also supply a scalar index.

        Returns:
            A new list of Python integers in policy order. Gymma can still
            repair padded slots before applying native Discrete offsets.

        Raises:
            ValueError: Wrong agent count, malformed row, fractional or
                nonnumeric index, or a slot outside the shared policy head.
        """
        return checked_discrete_actions(actions, self.n_agents, self.get_total_actions())

    def step(
        self, actions: Union[int, Sequence[int], ndarray]
    ) -> Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]:
        """Advance one joint action and return (team_reward, terminated, info).

        The base interface raises NotImplementedError.

        Args:
            actions (Union[int, Sequence[int], ndarray]): Discrete action or joint action in the
                action ordering exposed by this environment. Accepted for interface
                compatibility; this implementation does not read it directly.

        Returns:
            Tuple[Union[float, Sequence[float]], Union[bool, Sequence[bool]], Dict[str, Any]]: Team
                reward and terminal flag in cooperative mode, or per-agent rewards/flags where
                supported, followed by environment diagnostics.
        """
        raise NotImplementedError

    def get_obs(self) -> Union[ndarray, Sequence[ndarray]]:
        """Return the current observations in the environment's agent order.

        The base interface raises NotImplementedError.

        Returns:
            Union[ndarray, Sequence[ndarray]]: One observation per agent, in the ordering used
                by EpisodeBatch.
        """
        raise NotImplementedError

    def get_obs_agent(self, agent_id: int) -> ndarray:
        """Return the current observation for the selected agent.

        The base interface raises NotImplementedError.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            ndarray: Selected agent observation; adapters without this accessor raise
                NotImplementedError.
        """
        raise NotImplementedError

    def get_obs_size(self) -> Union[int, Tuple[int, ...]]:
        """Return the observation feature dimension or image shape advertised to the runner.

        The base interface raises NotImplementedError.

        Returns:
            Union[int, Tuple[int, ...]]: Flat observation width or image dimensions, excluding
                the agent axis.
        """
        raise NotImplementedError

    def get_state(self) -> ndarray:
        """Return the centralized state used by value mixers and centralized critics.

        The base interface raises NotImplementedError.

        Returns:
            ndarray: Centralized state features or image channels used by critics and mixers.
        """
        raise NotImplementedError

    def get_state_size(self) -> Union[int, Tuple[int, ...]]:
        """Return the centralized state dimensions used when allocating episode batches.

        The base interface raises NotImplementedError.

        Returns:
            Union[int, Tuple[int, ...]]: Centralized state width or image dimensions, excluding
                the batch axis.
        """
        raise NotImplementedError

    def get_avail_actions(self) -> Sequence[Sequence[int]]:
        """Return action-availability masks for all agents in their established order.

        The base interface raises NotImplementedError.

        Returns:
            Sequence[Sequence[int]]: Binary legal-action masks, with an outer entry for each
                agent.
        """
        raise NotImplementedError

    def get_avail_agent_actions(self, agent_id: int) -> Sequence[int]:
        """Return a binary mask of actions supported by the selected agent.

        The base interface raises NotImplementedError.

        Args:
            agent_id (int): Zero-based index identifying the selected agent or player. Accepted
                for interface compatibility; this implementation does not read it directly.

        Returns:
            Sequence[int]: Binary legal-action mask of length n_actions for the selected agent.
        """
        raise NotImplementedError

    def get_total_actions(self) -> int:
        """Return the common action-space width exposed to the controller.

        The base interface raises NotImplementedError.

        Returns:
            int: Number of discrete action slots in the controller output.
        """
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        raise NotImplementedError

    def reset(self) -> Tuple[Union[ndarray, Sequence[ndarray]], ndarray]:
        """Start a new episode and return initial observations and centralized state.

        The base interface raises NotImplementedError.

        Returns:
            Tuple[Union[ndarray, Sequence[ndarray]], ndarray]: Initial per-agent observations
                and centralized state, in that order.
        """
        raise NotImplementedError

    def render_frame(self) -> ndarray:
        """Read RGB pixels directly from a wrapped Gym simulator for video recording.

        Returns:
            A uint8 array with height, width and RGB axes. Separate camera views
            from multi-view simulators are tiled horizontally in agent order.

        Raises:
            RuntimeError: No native RGB renderer is available or rendering failed.
        """
        import inspect

        import numpy as np

        try:
            # Gymnasium wrappers no longer forward render(mode=...). The bundled
            # simulators still select the camera mode on their native render call.
            simulator = self.original_env.unwrapped
            if "mode" in inspect.signature(simulator.render).parameters:
                frame = simulator.render(mode="rgb_array")
            else:
                # Newer RWARE and LBF read render_mode on each call. Restore it
                # even on failure so a separate interactive viewer keeps its mode.
                previous = simulator.render_mode
                try:
                    simulator.render_mode = "rgb_array"
                    frame = simulator.render()
                finally:
                    simulator.render_mode = previous
            if isinstance(frame, (tuple, list)):
                return np.concatenate(frame, axis=1)
            return frame
        except (Exception, SystemExit) as exc:
            raise RuntimeError(
                f"save_video could not obtain RGB frames from {type(self).__name__}. "
                f"Check simulator rendering dependencies and display availability: {exc}"
            ) from exc

    def render(self) -> None:
        """Render the current environment state through the underlying environment.

        The base interface raises NotImplementedError.

        Returns:
            None: The concrete environment performs the requested operation; the base interface
                raises NotImplementedError.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release the underlying environment and any rendering resources.

        The base interface raises NotImplementedError.

        Returns:
            None: The concrete environment performs the requested operation; the base interface
                raises NotImplementedError.
        """
        raise NotImplementedError

    def seed(self) -> Any:
        """Provide the concrete environment's seeding interface.

        The base interface raises NotImplementedError.

        Returns:
            Any: Environment-defined seed result; the abstract base raises NotImplementedError.
        """
        raise NotImplementedError

    def save_replay(self) -> None:
        """Satisfy the runner replay interface; this adapter does not write a replay.

        The base interface raises NotImplementedError.

        Returns:
            None: The concrete environment performs the requested operation; the base interface
                raises NotImplementedError.
        """
        raise NotImplementedError

    def get_env_info(self) -> Dict[str, Any]:
        """Report dimensions for both the rollout buffer and the networks.

        Simulators can compute vector widths and counts with NumPy. EpisodeBatch
        expands an integer width to one feature axis, while critics add optional
        inputs to that same integer. Convert scalar integers here so both paths
        see a Python int before either interprets the shape.

        Returns:
            Dict[str, Any]: Counts, episode limit and observation/state dimensions.
            Structured shapes and per-agent spaces retain their original layout.
        """
        env_info = {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
        }
        return {
            key: int(value) if isinstance(value, np.integer) else value
            for key, value in env_info.items()
        }
