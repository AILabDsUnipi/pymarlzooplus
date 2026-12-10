from __future__ import annotations

import datetime
import time
from functools import partial
from multiprocessing.connection import Connection
from time import monotonic
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch as th
from torch.multiprocessing import Pipe, Process

from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.envs import REGISTRY as env_REGISTRY
from pymarlzooplus.utils.env_utils import check_env_installation
from pymarlzooplus.utils.exploration_hooks import make_explorer_hooks
from pymarlzooplus.utils.image_encoder_utils import ImageEncoder
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from torch import Tensor

    from pymarlzooplus.components.data_processing.transforms import Transform
    from pymarlzooplus.controllers.basic_controller import basicController
    from pymarlzooplus.controllers.maddpg_controller import maddpgController
    from pymarlzooplus.controllers.non_shared_controller import nonSharedController
    from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
    from pymarlzooplus.modules.explorers.cds_explorer import cdsExplorer
    from pymarlzooplus.modules.explorers.eoi_explorer import eoiExplorer
    from pymarlzooplus.modules.explorers.ices_explorer import icesExplorer
    from pymarlzooplus.modules.explorers.maven_explorer import mavenExplorer
    from pymarlzooplus.utils.logger_utils import Logger


# Based (very) heavily on SubprocVecEnv from OpenAI Baselines
# https://github.com/openai/baselines/blob/master/baselines/common/vec_env/subproc_vec_env.py
class ParallelRunner:
    """Collect one episode per subprocess into fixed episode-batch slots.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the algorithm options
            and environment-provided dimensions.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.
    """

    def __init__(self, args: SimpleNamespace, logger: Logger) -> None:
        """Create environment workers, communication pipes, and optional shared image encoding.

        Args:
            args (SimpleNamespace): Merged experiment settings, including the algorithm options
                and environment-provided dimensions.
            logger (Logger): Experiment logger receiving scalar training statistics and console
                messages.

        Returns:
            None: Initializes the instance in place.
        """

        # Check if the requirements for the selected environment are installed
        check_env_installation(args.env, env_REGISTRY, logger)

        self.preprocess = None
        self.groups = None
        self.scheme = None
        self.new_batch = None
        self.batch = None
        self.env_steps_this_run = None
        self.mac = None
        self.explorer = None
        if args.explorer == "maven":  # MAVEN uses a noise vector which augments the observation
            self.noise = None

        self.args = args
        self.logger = logger
        self.batch_size = self.args.batch_size_run

        # Enable multithreading access to GPU
        # Check if the start method is set to spawn, if not set it to spawn
        if th.multiprocessing.get_start_method(allow_none=True) is None:
            th.multiprocessing.set_start_method("spawn")

        # In case of pettingzoo and centralized image encoding, initialize image encoder here
        image_encoder = None
        if (
            self.args.env == "pettingzoo"
            and self.args.env_args["centralized_image_encoding"] is True
        ):
            image_encoder_args = [
                "parallel_runner",
                self.args.env_args["centralized_image_encoding"],
                self.args.env_args["trainable_cnn"],
                self.args.env_args["image_encoder"],
                self.args.env_args["image_encoder_batch_size"],
                self.args.env_args["image_encoder_use_cuda"],
            ]
            image_encoder = ImageEncoder(*image_encoder_args)
            image_encoder.share_memory()  # Make model parameters shareable across processes
            self.args.env_args["given_observation_space"] = image_encoder.observation_space
            self.logger.console_logger.info(image_encoder.print_info)

        # Make subprocesses for the envs
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.batch_size)])
        env_fn = env_REGISTRY[self.args.env]
        env_args = [self.args.env_args.copy() for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            # Give each worker a distinct deterministic seed while retaining the
            # experiment seed as the starting point for the worker set.
            env_args[i]["seed"] += i

        self.ps = [
            Process(
                target=env_worker,
                args=(
                    worker_conn,
                    CloudpickleWrapper(partial(env_fn, **env_arg)),
                    image_encoder,
                ),
            )
            for env_arg, worker_conn in zip(env_args, self.worker_conns)
        ]

        for p in self.ps:
            p.daemon = True
            p.start()

        # Get info from environment to be printed
        self.parent_conns[0].send(("get_print_info", None))
        time.sleep(5)  # Wait a little to initialize the environment and get the print info
        print_info = self.parent_conns[0].recv()
        if print_info != "None" and print_info is not None:
            self.logger.console_logger.info(print_info)
        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()
        self.episode_limit = self.env_info["episode_limit"]

        self.t = 0
        self.t_env = 0
        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}
        self.log_train_stats_t = -100000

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
        self.scheme = scheme
        self.groups = groups
        self.preprocess = preprocess

    def get_env_info(self) -> Dict[str, Any]:
        """Return environment dimensions and episode limits used to construct the batch scheme.

        Returns:
            Dict[str, Any]: Environment dimensions, agent/action counts, and episode limit used
                to allocate rollout tensors.
        """
        return self.env_info

    def save_replay(self) -> None:
        """Ask the first environment worker to save its replay.

        Returns:
            None: Updates checkpoint files or the existing instance's restored state.
        """
        self.parent_conns[0].send(("save_replay", None))

    def close_env(self) -> None:
        """Shut down owned environment workers and close both ends of their pipes.

        A normal close request lets each worker release its backend. All workers
        share a five-second grace period; remaining live processes are terminated
        and joined with a further one-second timeout per process. Broken pipes from
        already exited workers do not prevent cleanup of the remaining workers.
        Repeated calls are no-ops, including evaluation followed by outer cleanup.

        Returns:
            None: Marks this runner closed, requests worker shutdown, and releases
            its pipe handles. It does not affect processes owned by other runners.
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for parent_conn in self.parent_conns:
            try:
                parent_conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass  # The worker may already have exited after an environment error.
        # Use one grace-period deadline for the whole worker group, rather than
        # waiting five seconds again for every unresponsive environment.
        deadline = monotonic() + 5.0
        for worker in self.ps:
            worker.join(timeout=max(0.0, deadline - monotonic()))
        for worker in self.ps:
            if worker.is_alive():
                worker.terminate()
        for worker in self.ps:
            worker.join(timeout=1.0)
        # Retained pipe handles can keep captured subprocess output open even when
        # training has raised an error; close both endpoints after worker cleanup.
        for connection in (*self.parent_conns, *self.worker_conns):
            connection.close()

    def reset(self) -> Dict[str, Any]:
        """Reset workers and controller state, then store and return the initial pre-transition
        data.

        Returns:
            Dict[str, Any]: Reset workers and controller state, then store and return the
                initial pre-transition data.
        """
        self.batch = self.new_batch()

        # Reset the envs
        for parent_conn in self.parent_conns:
            parent_conn.send(("reset", None))

        # Reset hidden states
        self.mac.init_hidden(batch_size=self.batch_size)

        pre_transition_data = {"state": [], "avail_actions": [], "obs": []}

        # Get the obs, state and avail_actions back
        for parent_conn in self.parent_conns:
            data = parent_conn.recv()
            pre_transition_data["state"].append(data["state"])
            pre_transition_data["avail_actions"].append(data["avail_actions"])
            pre_transition_data["obs"].append(data["obs"])

        if (
            "hidden_states" in self.args.extra_in_buffer
            or "hidden_states_critic" in self.args.extra_in_buffer
        ):
            hidden_states_dict = self.mac.get_hidden_states()
            if "hidden_states" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states"] = hidden_states_dict["hidden_states"]
            if "hidden_states_critic" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states_critic"] = hidden_states_dict[
                    "hidden_states_critic"
                ]

        self.batch.update(pre_transition_data, ts=0)

        # In the case of MAVEN, at the beginning of each episode, sample the noise vector and add it to the batch.
        self.noise = self.explorer_hooks.episode_start(self.batch)

        self.t = 0
        self.env_steps_this_run = 0

        return pre_transition_data

    def run(self, test_mode: bool = False) -> Tuple[None, List[int]]:
        """Collect complete episodes and return their batch and episode returns.

        Args:
            test_mode (bool): Use evaluation action selection and statistics without increasing
                the training environment-step counter. Defaults to ``False``.

        Returns:
            Tuple[None, List[int]]: ``(batch, episode_returns)`` with initial and final
                observations stored.  The stored terminated flag distinguishes genuine terminal
                transitions from time-limit endings so value learners can retain the intended
                bootstrap term.
        """
        pre_transition_data = self.reset()

        episode_returns = [0 for _ in range(self.batch_size)]
        episode_lengths = [0 for _ in range(self.batch_size)]
        terminated = [False for _ in range(self.batch_size)]
        envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]
        final_env_infos = []  # may store extra stats like battle won. this is filled in ORDER OF TERMINATION

        while True:
            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch for each unterminated env
            actions, extra_returns = self.mac.select_actions(
                self.batch,
                t_ep=self.t,
                t_env=self.t_env,
                bs=envs_not_terminated,
                test_mode=test_mode,
            )

            # In the case of EOI, choose actions based on the explorer.
            actions = self.explorer_hooks.select_actions(
                actions, self.t, test_mode, pre_transition_data
            )

            cpu_actions = to_cuda(actions, "cpu").numpy()

            # Update the actions taken
            # Store behavior-policy statistics with the action that produced them;
            # PPO-style learners compare these against recomputed policy statistics.
            actions_chosen = {"actions": actions.unsqueeze(1)}
            if "log_probs" in self.args.extra_in_buffer:
                actions_chosen["log_probs"] = extra_returns["log_probs"].unsqueeze(1)
            if "values" in self.args.extra_in_buffer:
                actions_chosen["values"] = extra_returns["values"].unsqueeze(1)

            self.batch.update(actions_chosen, bs=envs_not_terminated, ts=self.t, mark_filled=False)

            # Send actions to each env
            # The action array contains active environments only, whereas pipe and
            # batch indices remain fixed for the full collection batch.
            action_idx = 0
            for idx, parent_conn in enumerate(self.parent_conns):
                if idx in envs_not_terminated:  # We produced actions for this env
                    if not terminated[
                        idx
                    ]:  # Only send the actions to the env if it hasn't terminated
                        parent_conn.send(("step", cpu_actions[action_idx]))
                    action_idx += 1  # actions is not a list over every env
                    # Rendering
                    if idx == 0 and test_mode and self.args.render:
                        parent_conn.send(("render", None))

            # Update envs_not_terminated
            envs_not_terminated = [b_idx for b_idx, termed in enumerate(terminated) if not termed]
            all_terminated = all(terminated)
            if all_terminated:
                break

            # Post-step data we will insert for the current timestep
            post_transition_data = {"reward": [], "terminated": []}
            # Data for the next step we will insert in order to select an action
            pre_transition_data = {"state": [], "avail_actions": [], "obs": []}
            # The next stored state carries the recurrent state after the current
            # policy step, allowing sampled training chunks to resume that history.
            if "hidden_states" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states"] = extra_returns["hidden_states"][
                    ~to_cuda(th.tensor(terminated), extra_returns["hidden_states"].device)
                ]
            if "hidden_states_critic" in self.args.extra_in_buffer:
                pre_transition_data["hidden_states_critic"] = extra_returns["hidden_states_critic"][
                    ~to_cuda(th.tensor(terminated), extra_returns["hidden_states_critic"].device)
                ]

            # Receive data back for each unterminated env
            for idx, parent_conn in enumerate(self.parent_conns):
                if not terminated[idx]:
                    data = parent_conn.recv()
                    # Remaining data for this current timestep
                    post_transition_data["reward"].append((data["reward"],))

                    episode_returns[idx] += data["reward"]
                    episode_lengths[idx] += 1
                    if not test_mode:
                        self.env_steps_this_run += 1

                    env_terminated = False
                    if data["terminated"]:
                        final_env_infos.append(data["info"])
                    # Time-limit endings stop collection but remain nonterminal for the
                    # learner bootstrap mask.
                    if data["terminated"] and not data["info"].get("episode_limit", False):
                        env_terminated = True
                    terminated[idx] = data["terminated"]
                    post_transition_data["terminated"].append((env_terminated,))

                    # Data for the next timestep needed to select an action
                    pre_transition_data["state"].append(data["state"])
                    pre_transition_data["avail_actions"].append(data["avail_actions"])
                    pre_transition_data["obs"].append(data["obs"])

            # Get print info for all env
            for idx, parent_conn in enumerate(self.parent_conns):
                parent_conn.send(("get_print_info", None))
                print_info = parent_conn.recv()
                if print_info != "None" and print_info is not None:
                    self.logger.console_logger.info(print_info)

            # Add post-transition data into the batch
            self.batch.update(
                post_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=False
            )

            # Move onto the next timestep
            self.t += 1

            # Add the pre-transition data
            self.batch.update(
                pre_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=True
            )

        if not test_mode:
            self.t_env += self.env_steps_this_run

        # Get stats back for each env
        for parent_conn in self.parent_conns:
            parent_conn.send(("get_stats", None))

        env_stats = []
        for parent_conn in self.parent_conns:
            env_stat = parent_conn.recv()
            env_stats.append(env_stat)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        infos = [cur_stats] + final_env_infos
        cur_stats.update(
            {k: sum(d.get(k, 0) for d in infos) for k in set.union(*[set(d) for d in infos])}
        )
        cur_stats["n_episodes"] = self.batch_size + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = sum(episode_lengths) + cur_stats.get("ep_length", 0)

        cur_returns.extend(episode_returns)

        n_test_runs = max(1, self.args.test_nepisode // self.batch_size) * self.batch_size
        if test_mode and (len(self.test_returns) >= n_test_runs):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if (
                self.mac.action_selector is not None
                and self.mac.action_selector.epsilon is not None
            ):
                self.logger.log_stat("epsilon", self.mac.action_selector.epsilon, self.t_env)
            self.log_train_stats_t = self.t_env

        return self.batch, episode_returns

    def _log(self, returns: Tensor, stats: Dict[str, float], prefix: str) -> None:
        """Log accumulated return/statistic means and clear the corresponding aggregation buffers.

        Args:
            returns (Tensor): Return targets aligned with the value predictions. Bootstrap-only
                observations and padding are excluded from the training objective.
            stats (Dict[str, float]): Accumulated environment statistics; the runner divides
                totals by the number of completed episodes when logging.
            prefix (str): Prefix attached to generated paths, labels, or logged statistic names.

        Returns:
            None: No value is returned.
        """
        self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
        self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(prefix + k + "_mean", v / stats["n_episodes"], self.t_env)
        stats.clear()


def env_worker(remote: Connection, env_fn: CloudpickleWrapper, image_encoder: str) -> None:
    """Serve environment lifecycle and stepping requests on one pipe.

    Args:
        remote (Connection): Worker endpoint receiving command/data pairs from
            ParallelRunner.
        env_fn (CloudpickleWrapper): Cloudpickle-wrapped environment factory.
        image_encoder (str): Optional encoder used to convert worker observations. Step
            responses contain both current transition outcomes and next-state inputs.
            Closing shuts down the environment and pipe before leaving the loop.

    Returns:
        None: No value is returned.
    """
    # Make environment
    env = env_fn.x()

    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            actions = data
            # Take a step in the environment
            reward, terminated, env_info = env.step(actions)
            # Return the observations, avail_actions and state to make the next action
            avail_actions = env.get_avail_actions()
            state = env.get_state()
            obs = env.get_obs()
            if image_encoder is not None:
                # 'obs' is tuple with a single element - a dictionary of observations, so we keep only this
                obs = image_encoder.observation(obs[0])
                state = np.concatenate(obs, axis=0).astype(
                    np.float32
                )  # Concatenate the encoded observations (vectors)
            remote.send(
                {
                    # Data for the next timestep needed to pick an action
                    "state": state,
                    "avail_actions": avail_actions,
                    "obs": obs,
                    # Rest of the data for the current timestep
                    "reward": reward,
                    "terminated": terminated,
                    "info": env_info,
                }
            )
        elif cmd == "reset":
            env.reset()
            avail_actions = env.get_avail_actions()
            state = env.get_state()
            obs = env.get_obs()
            if image_encoder is not None:
                # 'obs' is tuple with a single element - a dictionary of observations, so we let it as is since
                # the observations are in this format when coming from reset
                obs = image_encoder.observation(obs)
                # Concatenate the encoded observations (vectors)
                state = np.concatenate(obs, axis=0).astype(np.float32)
            remote.send({"state": state, "avail_actions": avail_actions, "obs": obs})
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_env_info":
            remote.send(env.get_env_info())
        elif cmd == "get_stats":
            remote.send(env.get_stats())
        elif cmd == "render":
            env.render()
        elif cmd == "save_replay":
            env.save_replay()
        elif cmd == "get_print_info":
            print_info = env.get_print_info()
            if print_info is None:
                remote.send("None")
            else:
                # Simulate the message format of the logger defined in _logging.py
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                print_info = f"\n[INFO {current_time}] parallel_runner " + print_info
                remote.send(print_info)
        else:
            raise NotImplementedError


class CloudpickleWrapper:
    """Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)

    Args:
        x (Callable[[], MultiAgentEnv]): Environment factory serialized to each spawned
            worker process.
    """

    def __init__(self, x: Callable[[], MultiAgentEnv]) -> None:
        """Retain the environment factory to be transferred to a spawned worker.

        Args:
            x (Callable[[], MultiAgentEnv]): Environment factory serialized to each spawned
                worker process.

        Returns:
            None: Initializes the instance in place.
        """
        self.x = x

    def __getstate__(self) -> bytes:
        """Serialize the wrapped factory with cloudpickle for multiprocessing transport.

        Returns:
            bytes: Cloudpickle payload encoding the wrapped environment factory.
        """
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob: bytes) -> None:
        """Restore the serialized factory when the wrapper is unpickled in a worker.

        Args:
            ob (bytes): Serialized payload produced by the wrapper's __getstate__ method.

        Returns:
            None: No value is returned.
        """
        import pickle

        self.x = pickle.loads(ob)
