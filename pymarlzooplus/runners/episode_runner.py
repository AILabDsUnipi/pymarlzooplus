from __future__ import annotations

import datetime
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import torch as th

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.envs import REGISTRY as env_REGISTRY
from pymarlzooplus.runners.episode_stats import log_episode_stats
from pymarlzooplus.utils.environments.env_utils import check_env_installation
from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.runtime import checkpoint_rng
from pymarlzooplus.utils.runtime.config_utils import resolve_image_encoding

if TYPE_CHECKING:
    from pymarlzooplus.components.data_processing.transforms import Transform
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.modules.explorers.cds_explorer import cdsExplorer
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.modules.explorers.ices_explorer import icesExplorer
    from pymarlzooplus.modules.explorers.maven_explorer import mavenExplorer
    from pymarlzooplus.utils.logger_utils import Logger
    from pymarlzooplus.utils.media.recording import FrameSink


class EpisodeRunner:
    """Collect one episode from a single environment using the PyMARL runner API.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
    """

    def __init__(self, args: SimpleNamespace, logger: Logger) -> None:
        """Create the environment and initialize collection counters and statistics.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.

        Returns:
            None: Initializes the instance in place.

        Raises:
            AssertionError: The episode runner was given more or fewer than one environment.
            ValueError: The environment is unavailable or an image mode switch is invalid.
        """

        # Check if the requirements for the selected environment are installed
        check_env_installation(args.env, env_REGISTRY, logger)

        self.batch = None
        self.new_batch = None
        self.mac = None
        self.explorer = None
        if args.explorer == "maven":  # MAVEN uses a noise vector which augments the observation
            self.noise = None

        self.args = args
        self.logger = logger
        self._closed: bool = False
        self.batch_size = self.args.batch_size_run
        assert self.batch_size == 1
        self.worker_seeds = [self.args.env_args["seed"]]

        # Direct callers may have skipped the configuration hook and training startup.
        if self.args.env == "pettingzoo":
            resolve_image_encoding(self.args.env_args, self.batch_size, self.logger.console_logger)
        env_args = self.args.env_args.copy()
        if self.args.env == "pettingzoo" and self.args.name == "updet":
            env_args["collect_entities"] = True
        self.env = env_REGISTRY[self.args.env](**env_args)
        # Get info from environment to be printed
        try:
            print_info = self.env.get_print_info()
            if print_info != "None" and print_info is not None:
                # Simulate the message format of the logger defined in _logging.py
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                self.logger.console_logger.info(
                    f"\n[INFO {current_time}] episode_runner {print_info}"
                )

            self.episode_limit = self.env.episode_limit
            self.t = 0
            self.t_env = 0

            self.train_returns: List[float] = []
            self.test_returns: List[float] = []
            self.train_lengths: List[int] = []
            self.test_lengths: List[int] = []
            self.train_stats: Dict[str, float] = {}
            self.test_stats: Dict[str, float] = {}

            # The first collection is due even for intervals longer than the run.
            self.log_train_stats_t: Optional[int] = None
        except BaseException:
            self.close_env()
            raise

    def setup(
        self,
        scheme: Dict[str, Dict[str, Any]],
        groups: Dict[str, int],
        preprocess: Dict[str, Tuple[str, Sequence[Transform]]],
        mac: Union[basicController, nonSharedController, maddpgController],
        explorer: Optional[Union[eoiExplorer, icesExplorer, mavenExplorer, cdsExplorer]],
    ) -> None:
        """Bind the batch schema, controller, and optional explorer after environment discovery.

        The batch factory allocates episode_limit + 1 time positions. Network and
        learner construction happens in ``run_sequential``; setup reuses those same
        objects for collection rather than constructing independent policies.

        Args:
            scheme (Dict[str, Dict[str, Any]]): Episode-field schema: each field specifies its
                shape, dtype, optional agent group, and whether it is constant within an
                episode.
            groups (Dict[str, int]): Sizes of named entity groups; the agents group contains the
                number of cooperating agents.
            preprocess (Dict[str, Tuple[str, Sequence[Transform]]]): Mapping from source fields
                to a derived field name and the transforms applied when the source is written.
            mac (Union[basicController, nonSharedController, maddpgController]): Controller
                providing the policy network and recurrent-state/action-selection interface.
            explorer (Optional[Union[eoiExplorer, icesExplorer, mavenExplorer, cdsExplorer]]): Optional
                exploration component that supplies intrinsic rewards, episode latents, or
                action modifications.

        Returns:
            None: No value is returned.
        """
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac
        self.explorer = explorer
        self.explorer_hooks = make_explorer_hooks(self.args.explorer, explorer)

    def get_env_info(self) -> Dict[str, Any]:
        """Return environment dimensions and episode limits used to construct the batch scheme.

        Returns:
            Dict[str, Any]: Environment dimensions, agent/action counts, and episode limit used
                to allocate rollout tensors.
        """
        return self.env.get_env_info()

    def capture_rng(self) -> Dict[str, Any]:
        """Capture the private reset streams after an episode.

        Returns:
            JSON data for the training environment. The replay writer owns
            the process streams shared with the policy and learner.
        """
        return {
            "runner": "episode",
            "environment": checkpoint_rng.capture_environment_rng(self.env, self.args.env),
        }

    def restore_rng(self, state: Dict[str, Any]) -> None:
        """Continue the saved environment sequence before collection resumes.

        Args:
            state: Single-environment snapshot from capture_rng().

        Returns:
            None. No reset or action is performed.

        Raises:
            ValueError: This snapshot belongs to a different or incomplete runner.
        """
        if not isinstance(state, dict) or state.get("runner") != "episode":
            raise ValueError("Expected replay random state for the episode runner")
        checkpoint_rng.restore_environment_rng(self.env, self.args.env, state.get("environment"))

    def save_replay(self) -> None:
        """Request an environment replay from the underlying environment.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.env.save_replay()

    def close_env(self) -> None:
        """Close the owned environment once, including repeated evaluation/finally cleanup.

        Mark the runner closed before invoking the backend so later cleanup calls
        cannot issue a second close against resources the backend has already released.

        Returns:
            None: Releases the environment's resources; subsequent calls are no-ops.
        """
        if self._closed:
            return
        self._closed = True
        self.env.close()

    def reset(self) -> None:
        """Allocate an empty batch, reset the environment, and reset the episode timestep.

        Returns:
            None: No value is returned.
        """
        # Drop the old rollout before the allocator constructs its replacement.
        self.batch = None
        self.batch = self.new_batch()
        self.env.reset()
        self.t = 0

    def _observation(self) -> Dict[str, Any]:
        """Collect one consistent observation, including the final bootstrap frame.

        Returns:
            Single-batch inputs. Shared image states are reconstructed by EpisodeBatch.
        """
        data = {
            "state": [None if self.batch.image_layout else self.env.get_state()],
            "avail_actions": [self.env.get_avail_actions()],
            "obs": [self.env.get_obs()],
        }
        if "updet_boxes" in self.batch.scheme:
            data["updet_boxes"] = [self.env.get_updet_boxes()]
        return data

    @th.no_grad()
    def run(
        self,
        test_mode: bool = False,
        video: Optional[FrameSink] = None,
        *,
        uniform_skills: bool = False,
    ) -> Tuple[EpisodeBatch, List[float]]:
        """Collect complete episodes and return their batch and episode returns.

        Pair each return with the number of executed transitions for logging.
        The batch rewards and the return passed to the caller stay on the raw scale.
        A fresh runner reports its first training episode immediately. Full replay
        restores the last report step. Reaching the budget closes the last window.
        Evaluation still waits for the full set of test episodes at that step.

        Args:
            test_mode (bool): Use evaluation action selection and statistics without increasing
                the training environment-step counter. Defaults to False.
            video: Optional callback receiving each worker's reset and post-step RGB frames.
            uniform_skills: Run the extra MAVEN test with a uniform skill per
                episode. Its environment statistics and returns use test_uni_.

        Returns:
            Tuple[EpisodeBatch, List[float]]: ``(batch, episode_returns)`` with initial and final
                observations stored.  The stored terminated flag distinguishes genuine terminal
                transitions from time-limit endings so value learners can retain the intended
                bootstrap term.

        Raises:
            ValueError: Uniform skills were requested outside MAVEN evaluation.
        """
        if uniform_skills and not test_mode:
            raise ValueError("Uniform skills require test_mode=True")
        self.reset()
        if video is not None:
            video(0, self.env.render_frame())

        terminated = False
        episode_return = 0
        env_info = {}

        self.mac.init_hidden(batch_size=self.batch_size)

        while not terminated:
            pre_transition_data = self._observation()
            self.batch.update(pre_transition_data, ts=self.t)

            # MAVEN holds one skill fixed across all agents and timesteps.
            if self.t == 0:
                self.noise = self.explorer_hooks.episode_start(
                    self.batch,
                    uniform_skills=uniform_skills,
                )

            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch of size 1
            actions, extra_returns = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
            )

            ## In the case of EOI, choose actions based on the explorer.
            actions = self.explorer_hooks.select_actions(
                actions, self.t, test_mode, pre_transition_data, self.batch
            )

            # Step
            reward, terminated, env_info = self.env.step(actions[0])

            # Render
            if video is not None:
                video(0, self.env.render_frame())
            if test_mode and self.args.render:
                self.env.render()

            ## Print info
            # Get info from environment to be printed
            print_info = self.env.get_print_info()
            if print_info != "None" and print_info is not None:
                # Simulate the message format of the logger defined in _logging.py
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                self.logger.console_logger.info(
                    f"\n[INFO {current_time}] episode_runner {print_info}"
                )

            # Keep track of episode return
            episode_return += reward

            # Keep the environment stop condition separate from the learner terminal
            # flag: reaching only the time limit should not erase a bootstrap target.
            post_transition_data = {
                "actions": actions,
                "reward": [(reward,)],
                "terminated": [(terminated and not env_info.get("episode_limit", False),)],
            }

            self.batch.update(post_transition_data, ts=self.t)

            self.t += 1

        # The action that ended the episode still needs a successor observation
        # for replay alignment. This extra slot is not another reward transition.
        self.batch.update(self._observation(), ts=self.t)

        # Select actions in the last stored state
        actions, extra_returns = self.mac.select_actions(
            self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
        )
        self.batch.update({"actions": actions}, ts=self.t)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        cur_lengths = self.test_lengths if test_mode else self.train_lengths
        test_prefix = "test_uni_" if uniform_skills else "test_"
        log_prefix = test_prefix if test_mode else ""
        cur_stats.update(
            {k: cur_stats.get(k, 0) + env_info.get(k, 0) for k in set(cur_stats) | set(env_info)}
        )

        if not test_mode:
            self.t_env += self.t

        cur_returns.append(episode_return)
        cur_lengths.append(self.t)

        log_test = test_mode and len(cur_returns) == self.args.test_nepisode
        log_train = not test_mode and (
            self.log_train_stats_t is None
            or self.t_env - self.log_train_stats_t >= self.args.runner_log_interval
            or self.t_env >= self.args.t_max
        )
        if log_test or log_train:
            log_episode_stats(
                self.logger,
                self.t_env,
                log_prefix,
                cur_returns,
                cur_lengths,
                cur_stats,
            )
        if log_train:
            if (
                self.mac.action_selector is not None
                and self.mac.action_selector.epsilon is not None
            ):
                self.logger.log_stat("epsilon", self.mac.action_selector.epsilon, self.t_env)
            self.log_train_stats_t = self.t_env

        return self.batch, [episode_return]
