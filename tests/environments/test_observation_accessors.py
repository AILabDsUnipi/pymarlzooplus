from __future__ import annotations

import unittest
from typing import Dict

import numpy as np
from numpy import ndarray
from torch import nn

from pymarlzooplus.envs.multiagentenv import MultiAgentEnv
from pymarlzooplus.envs.pettingzoo_wrapper import ObservationPZ, TimeLimitPZ, _PettingZooWrapper
from pymarlzooplus.utils.image_encoder_utils import ImageEncoder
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
    backend = AccessorBackend(image=mode != "vector", reverse=mode in ("vector", "deferred"))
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
                                self.assertEqual(list(observations[0]), ["second_0", "first_0"])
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
