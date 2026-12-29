from __future__ import annotations

import json
import unittest
from typing import Dict
from unittest import mock

import numpy as np
import torch
from gymnasium import spaces
from numpy import ndarray
from torch import nn

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, TimeLimitPZ, _PettingZooWrapper
from pymarlzooplus.runners.parallel_runner import _worker_observation
from pymarlzooplus.utils.media.image_encoder_utils import ImageEncoder
from pymarlzooplus.utils.runtime import checkpoint_rng
from tests.helpers.episode_ending_fixtures import ParallelEndingBackend, make_wrapped_ending
from tests.images.test_image_encoder_layouts import StridedEmbeddingModel, process_images


class AccessorBackend(ParallelEndingBackend):
    """Distinguish agents and transitions with vectors or constant RGB frames.

    Args:
        image: Select RGB frames instead of vectors with unequal feature counts.
        reverse: Reverse dictionary insertion order without changing agent identities.

    Attributes:
        reverse: Whether observations deliberately differ from possible_agents order.
        t: Transition counter maintained by the inherited reset and step methods.
    """

    def __init__(self, image: bool, reverse: bool) -> None:
        """Configure observation data while retaining the existing backend lifecycle.

        Args:
            image: Emit uint8 RGB arrays when true, float32 vectors otherwise.
            reverse: Reverse only the returned observation dictionary's insertion order.

        Returns:
            None: Initializes an open, deterministic two-agent environment.
        """
        super().__init__(image=image)
        self.reverse: bool = reverse

    def observations(self) -> Dict[str, ndarray]:
        """Encode both agent identity and the latest transition in each observation.

        Returns:
            Dict[str, ndarray]: Vectors shaped (3,) and (4,), or RGB frames shaped
                (224, 224, 3). The red channel identifies each image to the test encoder.
        """
        observations = {}
        for index, agent in enumerate(self.possible_agents):
            if self.image:
                observation = np.empty((224, 224, 3), dtype=np.uint8)
                observation[:] = (10 * index + self.t, 128, 255)
            else:
                observation = np.asarray([self.t, index, 0] + [9] * index, dtype=np.float32)
            observations[agent] = observation
        return dict(reversed(list(observations.items()))) if self.reverse else observations


def make_pettingzoo_accessor_fixture(mode: str, cooperative: bool) -> _PettingZooWrapper:
    """Connect controlled data to production reset, step, encoding and accessor methods.

    Args:
        mode: One of vector, raw, encoded or deferred, selecting the cached representation.
        cooperative: Select the team API or PettingZoo's per-agent dictionary API.

    Returns:
        _PettingZooWrapper: An owned environment that the caller must close. Only backend
            construction and pretrained weights are replaced; adapter methods remain real.
            Frozen features use the existing deterministic PyTorch embedding fixture.
    """
    backend = AccessorBackend(image=mode != "vector", reverse=True)
    time_limit = TimeLimitPZ(backend, "fixture", 5)
    wrapper = _PettingZooWrapper.__new__(_PettingZooWrapper)
    wrapper.original_env = backend
    wrapper._env = time_limit
    wrapper.step_function = time_limit.timelimit_step
    wrapper.key = "fixture"
    wrapper._seed = 0
    wrapper._frame_viewer = None
    wrapper._obs = None
    wrapper._info = None
    wrapper.n_agents = 2
    wrapper._agent_prefix = list(backend.possible_agents)
    wrapper._common_observation_space = False
    wrapper._is_image = mode != "vector"
    wrapper.sum_rewards = cooperative
    wrapper.trainable_cnn = mode == "raw"
    wrapper.centralized_image_encoding = mode == "deferred"
    if mode == "vector":
        wrapper.observation_space = {
            name: spaces.Box(-np.inf, np.inf, shape=(3 + index,), dtype=np.float32)
            for index, name in enumerate(backend.possible_agents)
        }
    else:
        wrapper.observation_space = (3, 224, 224) if mode == "raw" else (24,)

    if mode != "vector":
        if mode == "encoded":
            # Keep real batching, no-grad inference and flattening; replace only the
            # pretrained model/processor so these accessor checks need no downloads.
            encoder = ImageEncoder.__new__(ImageEncoder)
            nn.Module.__init__(encoder)
            encoder.device = "cpu"
            encoder.trainable_cnn = False
            encoder.centralized_image_encoding = False
            encoder.called_from = "env"
            encoder.image_encoder_batch_size = 2
            encoder.processor = process_images
            encoder.image_encoder = StridedEmbeddingModel("channels_last").eval()
            encoder.image_encoder_predict = encoder.sam_predict
        else:
            encoder = ImageEncoder("env", mode == "deferred", mode == "raw", "ResNet18", 2, False)

        observations = ObservationPZ.__new__(ObservationPZ)
        observations.env = time_limit
        observations.timelimit_env = time_limit
        observations.image_encoder = encoder
        wrapper._env = observations
        wrapper.step_function = observations.step
    return wrapper


class TestObservationAccessors(unittest.TestCase):
    """Exercise cached values, ownership and agent order across all six wrapper families."""

    def assert_observation(
        self,
        environment: MultiAgentEnv,
        agent_id: int,
        expected: ndarray,
        cached: ndarray,
    ) -> None:
        """Compare a per-agent observation with an independent value and its cache entry.

        Args:
            environment: Production wrapper with a completed reset or step.
            agent_id: Position in the wrapper's joint-action order.
            expected: Independent reference values with the required shape and dtype.
            cached: Array that get_obs exposes for the selected agent.

        Returns:
            None: Fails if selection changes values, axes, dtype or storage ownership.
        """
        observation = environment.get_obs_agent(agent_id)
        self.assertIsInstance(observation, np.ndarray)
        self.assertIs(observation, cached)
        self.assertEqual(observation.shape, expected.shape)
        self.assertEqual(observation.dtype, expected.dtype)
        np.testing.assert_array_equal(observation, expected)

    def test_gym_accessors_after_reset_step_and_reset_again(self) -> None:
        """Require every Gym wrapper to return each agent's latest cached vector.

        Returns:
            None: All five wrappers preserve values and storage across both backend API
                generations, two transitions and a subsequent reset.
        """
        for kind in ("gymma", "boxpushing", "capturetarget", "pressureplate", "overcooked"):
            for legacy in (False, True):
                with self.subTest(kind=kind, legacy=legacy):
                    environment = make_wrapped_ending(kind, "continuing", legacy=legacy, limit=5)
                    try:
                        for timestep in (0, 1, 2, 0):
                            if timestep == 0:
                                environment.reset()
                            else:
                                environment.step([0, 0])
                            observations = environment.get_obs()
                            for agent_id in range(2):
                                expected = np.asarray([timestep, agent_id, 0], dtype=np.float32)
                                self.assert_observation(
                                    environment,
                                    agent_id,
                                    expected,
                                    observations[agent_id],
                                )
                    finally:
                        environment.close()

    def test_pettingzoo_dictionary_order_and_unequal_vector_sizes(self) -> None:
        """Resolve agent IDs by possible_agents even when dictionary order is reversed.

        Returns:
            None: Each vector retains its own width after reset, step and repeated reset;
                an absent agent raises KeyError rather than returning another agent's data.
        """
        environment = make_pettingzoo_accessor_fixture("vector", cooperative=False)
        try:
            for timestep in (0, 1, 0):
                if timestep == 0:
                    environment.reset(seed=0)
                else:
                    environment.step([0, 0])
                observations = environment.get_obs()
                self.assertEqual(list(observations), ["second_0", "first_0"])
                for agent_id, agent in enumerate(environment.get_agent_prefix()):
                    expected = np.asarray(
                        [timestep, agent_id, 0] + [9] * agent_id,
                        dtype=np.float32,
                    )
                    self.assert_observation(environment, agent_id, expected, observations[agent])
                self.assertIs(environment.get_obs(), observations)
            del observations["first_0"]
            with self.assertRaises(KeyError):
                environment.get_obs_agent(0)
        finally:
            environment.close()

    def test_pettingzoo_state_retains_missing_agent_slots(self) -> None:
        """Check the central state after departures without adding public observations.

        Returns:
            None. Equal and unequal vectors, encoded features and raw images
            retain their declared positions through the last observation.
        """
        for mode in ("common", "unequal", "encoded", "raw"):
            with self.subTest(mode=mode):
                image = mode in ("encoded", "raw")
                env = make_pettingzoo_accessor_fixture("encoded" if image else "vector", False)
                self.addCleanup(env.close)
                env._common_observation_space = mode != "unequal"
                if mode == "common":
                    env.observation_space = spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
                if mode == "raw":
                    env.observation_space = (3, 4, 5)
                    env.trainable_cnn = True
                first_shape = env.observation_space if image else (3,)
                second_shape = (4,) if mode == "unequal" else first_shape
                first = np.full(first_shape, 3, dtype=np.float32)
                second = np.full(second_shape, 7, dtype=np.float32)
                combine = np.stack if mode in ("raw", "common") else np.concatenate
                expected = combine([first, second])
                shape = expected.shape if expected.ndim > 1 else expected.size
                self.assertEqual(env.get_state_size(), shape)
                width = env.get_obs_size()
                env._obs = {"second_0": second, "first_0": first}
                np.testing.assert_array_equal(env.get_state(), expected)
                del env._obs["first_0"]
                np.testing.assert_array_equal(env.get_state(), combine([first * 0, second]))
                self.assertIs(env.get_obs_agent(1), second)
                with self.assertRaises(KeyError):
                    env.get_obs_agent(0)
                env._obs.clear()
                np.testing.assert_array_equal(env.get_state(), expected * 0)
                self.assertEqual(env.get_state().dtype, np.float32)
                self.assertEqual(env.get_obs(), {})
                self.assertEqual(env.get_state_size(), shape)
                self.assertEqual(env.get_obs_size(), width)

    def test_pettingzoo_options_reach_the_backend(self) -> None:
        """Check construction with API, Sacred and command-line option forms.

        Returns:
            None. The factory sees the same settings, constructor seeds give
            the same first action sequence and malformed inputs fail before
            a simulator is opened.
        """
        source = {"n_pistons": 6}
        expected = None
        factory = "pymarlzooplus.envs.pettingzoo_wrapper.pettingzoo_make"
        for options in (
            source,
            ("n_pistons", 6),
            [["n_pistons", 6]],
            "('n_pistons',6),",
            "[('n_pistons',6)]",
            "{'n_pistons': 6}",
        ):
            backend = ParallelEndingBackend()
            backend.max_cycles = 5
            backend.max_num_agents = 2
            backend.observation_space = mock.Mock(
                return_value=spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
            )
            backend.action_space = mock.Mock(return_value=spaces.Discrete(10))
            with mock.patch(factory, return_value=backend) as create:
                env = _PettingZooWrapper("fixture", time_limit=5, kwargs=options, seed=41)
                self.addCleanup(env.close)
                self.assertEqual(env.get_obs_size(), (3,))
                self.assertEqual(env.get_state_size(), (2, 3))
                create.assert_called_once_with(
                    "fixture",
                    {"n_pistons": 6, "max_cycles": 5, "render_mode": "rgb_array"},
                )
                env.reset()
                draws = [env.sample_actions() for _ in range(10)]
                if expected is None:
                    expected = draws
                self.assertEqual(draws, expected)
        self.assertEqual(source, {"n_pistons": 6})
        with mock.patch(factory) as create:
            for invalid in ("dict(n_pistons=6)", "n_pistons", ["bad"], [(1, 2)], [("x", 1, 2)]):
                with self.assertRaisesRegex(ValueError, "kwargs"):
                    _PettingZooWrapper("fixture", time_limit=5, kwargs=invalid)
            create.assert_not_called()

    def test_pettingzoo_samples_replay_at_reset_and_checkpoint(self) -> None:
        """Check action sampling independently of backend and reset randomness.

        Returns:
            None. Explicit resets reproduce actions, unseeded resets advance
            the sequence and a JSON checkpoint restores the next draws for
            both integer and continuous actions.
        """
        for space in (
            spaces.Discrete(7, start=2, seed=41),
            spaces.Box(-1, 1, shape=(2,), dtype=np.float32, seed=41),
        ):
            environment = make_pettingzoo_accessor_fixture("vector", False)
            self.addCleanup(environment.close)
            if isinstance(space, spaces.Box):
                environment.key = "waterworld_v4"
            with mock.patch.object(
                environment.original_env,
                "action_space",
                create=True,
                return_value=space,
            ):
                environment.reset(seed=19)
                backend = json.dumps(space.np_random.bit_generator.state)
                initial = json.dumps(environment.np_random.bit_generator.state)
                actions = [environment.sample_actions() for _ in range(12)]
                for joint in actions:
                    self.assertTrue(all(space.contains(action) for action in joint))
                environment.reset(seed=19)
                np.testing.assert_array_equal(
                    [environment.sample_actions() for _ in range(12)],
                    actions,
                )
                self.assertEqual(json.dumps(space.np_random.bit_generator.state), backend)
                self.assertEqual(json.dumps(environment.np_random.bit_generator.state), initial)
                saved = checkpoint_rng.capture_environment_rng(environment, "pettingzoo")
                environment.reset()
                next_seed = environment.seed()
                expected = [environment.sample_actions() for _ in range(12)]
                self.assertFalse(np.array_equal(actions, expected))
                environment.reset(seed=97)
                checkpoint_rng.restore_environment_rng(
                    environment,
                    "pettingzoo",
                    json.loads(json.dumps(saved)),
                )
                environment.reset()
                self.assertEqual(environment.seed(), next_seed)
                np.testing.assert_array_equal(
                    [environment.sample_actions() for _ in range(12)],
                    expected,
                )
                del saved["actions"]
                with self.assertRaisesRegex(ValueError, "Incompatible environment"):
                    checkpoint_rng.restore_environment_rng(environment, "pettingzoo", saved)

    def test_continuous_actions_keep_their_space_through_step(self) -> None:
        """Check sampler output and tensor actions at the actual backend boundary.

        Returns:
            None. Box actions preserve dimensions, dtype and agent ownership.
            A bad shape fails before any agent can advance the simulator.
        """
        environment = make_pettingzoo_accessor_fixture("vector", False)
        self.addCleanup(environment.close)
        backend = environment.original_env
        environment.reset(seed=19)
        for shape in ((1,), (2,), (4,), (2, 2)):
            with self.subTest(shape=shape):
                space = spaces.Box(-1, 1, shape=shape, dtype=np.float32)
                with mock.patch.object(
                    backend,
                    "action_space",
                    return_value=space,
                ), mock.patch.object(backend, "step", wraps=backend.step) as step:
                    sampled = environment.sample_actions()
                    joint = torch.tensor(np.stack(sampled), dtype=torch.float64, requires_grad=True)
                    for actions in (sampled, joint, list(joint), joint.tolist()):
                        environment.reset(seed=19)
                        environment.step(actions)
                        actual = step.call_args.args[0]
                        self.assertEqual(list(actual), backend.agents)
                        for agent, original in zip(backend.agents, sampled):
                            self.assertIsInstance(actual[agent], np.ndarray)
                            self.assertTrue(space.contains(actual[agent]))
                            np.testing.assert_array_equal(actual[agent], original)
                    with self.assertRaisesRegex(ValueError, "second_0"):
                        environment.step([sampled[0], np.zeros(3)])
                    self.assertEqual(step.call_count, 4)

    def test_discrete_tensors_are_scalar_actions_in_every_live_slot(self) -> None:
        """Check both team and individual discrete policies with singleton columns.

        Returns:
            None. Each backend receives a Python integer indexed by the right name.
        """
        for cooperative in (False, True):
            with self.subTest(cooperative=cooperative):
                environment = make_pettingzoo_accessor_fixture("vector", cooperative)
                self.addCleanup(environment.close)
                backend = environment.original_env
                environment.reset(seed=19)
                with mock.patch.object(backend, "step", wraps=backend.step) as step:
                    for invalid in ([2, 0.5], [2, [0, 1]], [2, -1], [2, 3]):
                        with self.assertRaisesRegex(ValueError, "second_0"):
                            environment.step(invalid)
                    step.assert_not_called()
                    environment.step(torch.tensor([[2], [1]], dtype=torch.long))
                    step.assert_called_once_with({"first_0": 2, "second_0": 1})
                    for value in step.call_args.args[0].values():
                        self.assertIs(type(value), int)

    def test_discrete_actions_respect_each_agents_start_and_size(self) -> None:
        """Check nonzero starts and heterogeneous discrete spaces at the backend.

        Returns:
            None. Both endpoints work for each agent. Invalid indices never
            reach the simulator, even when legal for the other agent.
        """
        environment = make_pettingzoo_accessor_fixture("vector", False)
        self.addCleanup(environment.close)
        backend = environment.original_env
        environment.reset(seed=19)
        action_spaces = {
            "first_0": spaces.Discrete(3),
            "second_0": spaces.Discrete(2, start=4),
        }
        with mock.patch.object(
            backend,
            "action_space",
            side_effect=action_spaces.__getitem__,
        ), mock.patch.object(backend, "step", wraps=backend.step) as step:
            for joint, agent in (
                ([4, 5], "first_0"),
                ([0, 2], "second_0"),
                ([2, 6], "second_0"),
            ):
                with self.assertRaisesRegex(ValueError, agent):
                    environment.step(joint)
            step.assert_not_called()
            for joint in ([0, 4], [2, 5]):
                environment.step(joint)
                step.assert_called_with(dict(zip(backend.possible_agents, joint)))

    def test_explicit_worker_seeds_and_departing_image_agents(self) -> None:
        """Forward seeds exactly and preserve the surviving agent's own features."""
        for survivor in ("first_0", "second_0"):
            environment = make_pettingzoo_accessor_fixture("encoded", False)
            self.addCleanup(environment.close)
            backend = environment.original_env
            with mock.patch.object(backend, "reset", wraps=backend.reset) as reset:
                environment.reset(seed=1234)
                environment.reset()
                environment.reset(seed=1234)
                environment.reset()
                seeds = [call.kwargs["seed"] for call in reset.call_args_list]
                self.assertEqual(seeds[::2], [1234, 1234])
                self.assertEqual(seeds[1], seeds[3])

            backend.agents = [survivor]
            result = (
                {survivor: backend.observations()[survivor]},
                {survivor: 0.0},
                {survivor: False},
                {survivor: False},
                {survivor: {}},
            )
            with mock.patch.object(
                backend,
                "action_space",
                create=True,
                return_value=spaces.Discrete(3),
            ), mock.patch.object(backend, "step", return_value=result) as step:
                actions = environment.sample_actions()
                environment.step(actions)
                step.assert_called_once_with({survivor: actions[0]})
            self.assertEqual(list(environment.get_obs()), [survivor])
            expected = 0 if survivor == "first_0" else 1000
            self.assertEqual(environment.get_obs()[survivor][0], expected)
            padded = environment.get_state().reshape(2, 24)
            slot = int(survivor == "second_0")
            np.testing.assert_array_equal(padded[slot], environment.get_obs()[survivor])
            np.testing.assert_array_equal(padded[1 - slot], np.zeros(24))
            previous = environment.get_info()
            environment.reset(seed=7)
            self.assertIsNot(environment.get_info(), previous)
            self.assertFalse(environment.get_info()["TimeLimit.truncated"])


    def test_teams_preserve_slots_after_local_and_shared_encoding(self) -> None:
        """Missing images contribute zero features even when the encoder has a bias."""
        source = make_pettingzoo_accessor_fixture("encoded", True)
        self.addCleanup(source.close)
        encoder = source._env.image_encoder
        for mode in ("encoded", "deferred"):
            environment = make_pettingzoo_accessor_fixture(mode, True)
            self.addCleanup(environment.close)
            environment.observation_space = (24,)
            environment.action_space = 3
            environment.reset(seed=7)
            backend = environment.original_env
            backend.agents = ["second_0"]
            with mock.patch.object(
                backend,
                "action_space",
                create=True,
                return_value=spaces.Discrete(3),
            ), mock.patch.object(backend, "step") as step:
                for names in (["second_0"], []):
                    frames = {name: backend.observations()[name] for name in names}
                    step.return_value = (frames, {}, {}, {}, {})
                    actions = environment.sample_actions()
                    environment.step(actions)
                    step.assert_called_with({"second_0": actions[1]})
                    payload = _worker_observation(
                        environment,
                        encoder if mode == "deferred" else None,
                    )
                    expected = np.zeros((2, 24), dtype=np.float32)
                    if names:
                        expected[1] = np.arange(24, dtype=np.float32) + 1000
                    np.testing.assert_array_equal(payload["obs"], expected)
                    np.testing.assert_array_equal(payload["state"], expected.flatten())

    def test_pettingzoo_image_representations_after_reset_and_step(self) -> None:
        """Preserve processed image tuples/dictionaries and deferred raw RGB payloads.

        Returns:
            None: Exact agent-specific pixels/features, shapes, dtypes and cache ownership
                survive reset, step and repeated reset. Accessors never invoke an encoder.
        """
        cases = [
            (mode, cooperative)
            for mode in ("raw", "encoded")
            for cooperative in (False, True)
        ]
        # Deferred encoding is the cooperative parallel-runner transport contract.
        cases.append(("deferred", True))
        for mode, cooperative in cases:
            with self.subTest(mode=mode, cooperative=cooperative):
                environment = make_pettingzoo_accessor_fixture(mode, cooperative)
                try:
                    for timestep in (0, 1, 0):
                        if timestep == 0:
                            environment.reset(seed=0)
                        else:
                            environment.step([0, 0])
                        observations = environment.get_obs()
                        if mode == "encoded":
                            model = environment._env.image_encoder.image_encoder
                            encoding_calls = len(model.outputs)
                        for agent_id, agent in enumerate(environment.get_agent_prefix()):
                            image_id = 10 * agent_id + timestep
                            if mode == "encoded":
                                expected = np.arange(24, dtype=np.float32) + 100 * image_id
                            else:
                                expected = np.empty((224, 224, 3), dtype=np.uint8)
                                expected[:] = (image_id, 128, 255)
                                if mode == "raw":
                                    expected = expected.transpose(2, 0, 1)
                            if mode == "deferred":
                                self.assertEqual(list(observations[0]), ["first_0", "second_0"])
                                cached = observations[0][agent]
                            elif cooperative:
                                cached = observations[agent_id]
                            else:
                                cached = observations[agent]
                            self.assert_observation(environment, agent_id, expected, cached)
                        self.assertIs(environment.get_obs(), observations)
                        if mode == "encoded":
                            self.assertEqual(len(model.outputs), encoding_calls)
                finally:
                    environment.close()


if __name__ == "__main__":
    unittest.main()
