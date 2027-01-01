from __future__ import annotations

import unittest
from typing import Any, Dict

import numpy as np
import torch

from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
from pymarlzooplus.utils.updet.updet_images_utils import VISUAL_ENTITIES, local_boxes
from tests.helpers.component_helpers import (
    REGISTRIES,
    buffers,
    make_learner,
    seed_everything,
    small_args,
)


def _agent(env: str, width: int, n_agents: int, **options: Any) -> torch.nn.Module:
    """Construct the registered UPDeT policy for a particular local observation format.

    Args:
        env: Wrapper name.
        width: Local vector width, including any padding across roles.
        n_agents: Number of observer rows in one environment.
        **options: Wrapper key and options defining the layout.

    Returns:
        The actual policy held by the registered controller, in evaluation mode.
    """
    args = small_args("updet", env=env, env_args=options, n_agents=n_agents, unit_dim=width)
    scheme = {"obs": {"vshape": width, "group": "agents"}}
    mac = REGISTRIES["controllers"][args.mac](scheme, {"agents": n_agents}, args)
    return mac.agent.eval()


class TestLocalEntities(unittest.TestCase):
    """Check token semantics, masking and the information available to decentralized policies."""

    def setUp(self) -> None:
        """Fix network initialization and replay sampling before each independent test."""
        seed_everything()

    def test_foraging_visibility_memory_and_observer_isolation(self) -> None:
        """A teammate's private row cannot affect the observer, but a visible player can."""
        for version in (2, 3):
            with self.subTest(version=version):
                key = f"lbforaging:Foraging-4s-11x11-3p-2f-coop-v{version}"
                agent = _agent("gymma", 15, 3, key=key)
                # Two foods, self, two other players. The second food and last player
                # lie outside the observer's view. The first food is at the origin.
                row = [0, 0, 2, -1, -1, 0, 2, 2, 1, 2, 3, 1, -1, -1, 0]
                x = torch.tensor(row, dtype=torch.float32).repeat(6, 1, 1)
                hidden = agent.init_hidden().expand(6, 1, -1)
                tokens, valid = agent.tokenizer(x)
                self.assertEqual(valid[0].tolist(), [True, True, False, True, False])
                self.assertFalse(torch.equal(tokens[0, 0], tokens[0, 1]))
                q, memory = agent(x, hidden)

                changed = x.clone()
                changed[1] += 5
                changed[0, 0, 5] = float("nan")
                changed[0, 0, 14] = 900
                q2, h2 = agent(changed, hidden)
                torch.testing.assert_close(q[0], q2[0], rtol=0, atol=0)
                torch.testing.assert_close(memory[0], h2[0], rtol=0, atol=0)
                self.assertFalse(torch.equal(q[1], q2[1]))
                q2.sum().backward()
                self.assertTrue(torch.isfinite(agent.tokenizer.project.weight.grad).all())

                changed[0, 0, 11] += 2
                q3, h3 = agent(changed, hidden)
                self.assertFalse(torch.equal(q[0], q3[0]))
                self.assertFalse(torch.equal(memory[0], h3[0]))

    def test_foraging_food_override_preserves_player_and_food_fields(self) -> None:
        """Decode the configured food capacity before inferring player widths.

        Returns:
            None. Both directions of a silent width collision preserve the
            observer, teammate visibility and vacant food slots. Reducing a
            5x5 task to two foods also gives a valid four-player layout.
        """
        for version in (2, 3):
            key = f"lbforaging:Foraging-2s-11x11-3p-2f-coop-v{version}"
            for foods, levels in ((1, True), (3, False)):
                with self.subTest(version=version, foods=foods):
                    options = dict(key=key, max_num_food=foods, observe_agent_levels=levels)
                    size = 3 if levels else 2
                    start = 3 * foods
                    width = start + 3 * size
                    agent = _agent("gymma", width, 3, **options)
                    indices = agent.tokenizer.indices[0]
                    self.assertEqual(indices[0, :size].tolist(), list(range(start, start + size)))
                    self.assertEqual(indices[3:].flatten().tolist(), list(range(start)))
                    self.assertEqual(sorted(indices[indices < width].tolist()), list(range(width)))

                    # Only self, the first teammate and the first food are visible.
                    row = [0, 1, 2] + [-1, -1, 0] * (foods - 1)
                    row += [2, 2, 1][:size] + [1, 2, 2][:size] + [-1, -1, 0][:size]
                    x = torch.tensor(row, dtype=torch.float32).repeat(3, 1, 1)
                    _, valid = agent.tokenizer(x)
                    self.assertEqual(valid[0].nonzero().flatten().tolist(), [0, 1, 3])

            key = f"lbforaging:Foraging-5x5-4p-3f-coop-v{version}"
            agent = _agent("gymma", 18, 4, key=key, max_num_food=2, lbf_food_placement="exact")
            self.assertEqual(agent.tokenizer.indices[0, 0].tolist(), [6, 7, 8])

    def test_invalid_keys_are_excluded_at_every_depth(self) -> None:
        """Removing masked tokens must match running the full padded sequence."""
        agent = _agent("gymma", 12, 2, key="lbforaging:Foraging-2s-12x12-2p-2f-coop-v3")
        tokens = torch.randn(2, 4, 8, requires_grad=True)
        memory = torch.randn(2, 1, 8)
        valid = torch.tensor([[True, False, True, False]] * 2)
        padded = agent.transformer(tokens, memory, valid)
        compact = agent.transformer(tokens[:, ::2], memory, valid[:, ::2])
        torch.testing.assert_close(padded[:, [0, 2, 4]], compact)
        padded[:, [0, 4]].square().sum().backward()
        self.assertEqual(torch.count_nonzero(tokens.grad[:, 1::2]).item(), 0)
        self.assertGreater(torch.count_nonzero(tokens.grad[:, 2]).item(), 0)

    def test_mpe_role_layouts_cover_only_real_fields(self) -> None:
        """Verify field ownership for every registered family, including padded roles."""
        scenarios = {
            "SimpleSpread-3": [18] * 3,
            "SimpleSpread-8": [48] * 8,
            "DoubleSpread-4ag": [14] * 4,
            "ClimbingSpread": [14, 14],
            "SimpleSpeakerListener": [3, 11],
            "MultiSpeakerListener": [13] * 4 + [8] * 4,
            "SimpleAdversary": [8, 10, 10],
            "SimpleCrypto": [4, 8, 8],
            "SimplePush": [8, 19],
            "SimpleReference": [21, 21],
            "SimpleTag": [16, 16, 16, 14],
            "SimpleWorldComm": [34] * 4 + [28] * 2,
            "SparsePredatorPrey": [16, 16, 16, 14],
            "CooperativePredatorPrey": [16] * 3,
        }
        for scenario, sizes in scenarios.items():
            with self.subTest(scenario=scenario):
                width = max(sizes)
                key = f"mpe:{scenario}-v0"
                agent = _agent("gymma", width, len(sizes), key=key)
                x = torch.randn(len(sizes), 1, width)
                for i, size in enumerate(sizes):
                    fields = agent.tokenizer.indices[i].flatten()
                    self.assertEqual(sorted(fields[fields < width].tolist()), list(range(size)))
                    x[i, :, size:] = float("nan")
                q, h = agent(x, agent.init_hidden().expand(len(sizes), 1, -1))
                self.assertTrue(torch.isfinite(q).all() and torch.isfinite(h).all())

    def test_mpe_tokens_follow_the_effective_scenario(self) -> None:
        """Compare native MPE task layouts with aliases and factory overrides.

        Returns:
            None. The same role gets the same field indices and visibility
            rules even when the registered task names a different scenario.
        """
        qualified = "pymarlzooplus.envs.multiagent_particle_envs.mpe:"
        for task, module, width, count in (
            ("SimpleSpread-3", "simple_spread", 18, 3),
            ("DoubleSpread-4ag", "simple_doublespread", 14, 4),
            ("SimpleWorldComm", "simple_world_comm", 34, 6),
            ("SimpleTag", "sparse_predator_prey", 16, 4),
            ("SparsePredatorPrey", "sparse_predator_prey", 16, 4),
            ("CooperativePredatorPrey", "cooperative_predator_prey", 16, 3),
        ):
            canonical = _agent("gymma", width, count, key=f"mpe:{task}-v0")
            if task == "CooperativePredatorPrey":
                self.assertEqual(
                    canonical.tokenizer.indices[:, -1].tolist(),
                    [[12, 13, 14, 15]] * 3,
                )
            override: Dict[str, Any] = dict(key="mpe:SimpleReference-v0", scenario_name=module)
            if module == "simple_doublespread":
                override["world_options"] = {"N": count}
            for options in (dict(key=qualified + task + "-v0"), override):
                with self.subTest(task=task, options=options):
                    selected = _agent("gymma", width, count, **options)
                    torch.testing.assert_close(
                        selected.tokenizer.indices,
                        canonical.tokenizer.indices,
                    )
                    observations = torch.randn(count, 1, width)
                    selected.load_state_dict(canonical.state_dict())
                    actual = selected.tokenizer(observations)
                    expected = canonical.tokenizer(observations)
                    for left, right in zip(actual, expected):
                        torch.testing.assert_close(left, right)

        single = _agent("gymma", 4, 1, key="mpe:SimpleReference-v0", scenario_name="simple")
        indices = single.tokenizer.indices[0].flatten()
        self.assertEqual(indices[indices < 4].tolist(), [0, 1, 2, 3])

    def test_climbing_spread_landmark_ids_preserve_order_and_learn(self) -> None:
        """Exchange the five- and eleven-point goals without moving either agent.

        Returns:
            None. Shared tokens give identical action values and memory up to
            rounding. Distinct types break that symmetry using only the slot
            order in the existing observation. All three embeddings learn.
        """
        key = "mpe:ClimbingSpread-v0"
        # Two agents, two arrangements and an unchanged seven-point landmark.
        original = torch.zeros(2, 1, 14)
        original[:, 0, 4:10] = torch.tensor([-0.32, 0, 0, 0.9, 0.32, 0])
        swapped = original.clone()
        swapped[:, :, 4:6] = original[:, :, 8:10]
        swapped[:, :, 8:10] = original[:, :, 4:6]
        for enabled in (False, True):
            args = small_args(
                "updet",
                env="gymma",
                env_args={"key": key},
                n_agents=2,
                n_actions=5,
                unit_dim=14,
                state_shape=28,
                episode_limit=2,
                climbing_spread_landmark_ids=enabled,
            )
            info = {"obs_shape": 14, "state_shape": 28, "n_actions": 5}
            scheme, groups, prep = build_episode_scheme(args, info)
            batch = buffers.EpisodeBatch(scheme, groups, 2, 3, preprocess=prep)
            mac, learner, _ = make_learner(args, batch.scheme, groups)
            agent = mac.agent
            expected = [0, 1, 2, 3, 4] if enabled else [0, 1, 1, 1, 2]
            self.assertEqual(agent.tokenizer.types.tolist(), [expected, expected])
            hidden = agent.init_hidden().expand(2, 1, -1)
            with torch.no_grad():
                before = agent(original, hidden)
                after = agent(swapped, hidden)
            for left, right in zip(before, after):
                if enabled:
                    self.assertFalse(torch.allclose(left, right))
                else:
                    torch.testing.assert_close(left, right, rtol=0, atol=1e-6)
            if not enabled:
                continue

            views = torch.stack((original[:, 0], swapped[:, 0]))[:, None].expand(-1, 3, -1, -1)
            batch.update(
                {
                    "obs": views,
                    "state": views.flatten(2),
                    "actions": torch.zeros_like(batch["actions"]),
                    "avail_actions": torch.ones_like(batch["avail_actions"]),
                    "reward": torch.randn_like(batch["reward"]),
                    "terminated": torch.zeros_like(batch["terminated"]),
                }
            )
            weight = agent.tokenizer.kind.weight
            initial = weight.detach().clone()
            learner.train(batch, 10, 0)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertTrue(torch.isfinite(weight).all())
            for i in (1, 2, 3):
                self.assertFalse(torch.equal(initial[i], weight[i]))

    def test_mpe_pairing_and_occlusion(self) -> None:
        """Bind each message to its own teammate and respect forest-masked observations."""
        policy = _agent("gymma", 18, 3, key="mpe:SimpleSpread-3-v0")
        self.assertEqual(policy.tokenizer.indices[0, -2].tolist(), [10, 11, 14, 15])
        self.assertEqual(policy.tokenizer.indices[0, -1].tolist(), [12, 13, 16, 17])

        world = _agent("gymma", 34, 6, key="mpe:SimpleWorldComm-v0")
        x = torch.zeros(6, 1, 34)
        _, hidden = world.tokenizer(x)
        self.assertTrue(hidden[0].all())  # The leader sees through forests.
        self.assertFalse(hidden[1, -1])
        x[1, 0, 26] = 1  # Velocity of the second prey.
        _, visible = world.tokenizer(x)
        self.assertTrue(visible[1, -1])
        self.assertFalse(visible[1, -2])

    def test_equal_width_grid_and_vector_use_different_self_fields(self) -> None:
        """Distinguish a 3x3 LBF grid from three foods and six player triples.

        Returns:
            None. A walkable empty cell remains visible. Zero boundary cells
            are hidden and the observer occurs only in the first token.
        """
        for version in (2, 3):
            with self.subTest(version=version):
                key = f"lbforaging:Foraging-1s-11x11-6p-3f-coop-v{version}"
                named = key.replace("Foraging-", "Foraging-grid-")
                vector = _agent("gymma", 27, 6, key=key)
                grid = _agent("gymma", 27, 6, key=key, grid_observation=True)
                registered = _agent("gymma", 27, 6, key=named)
                override = _agent("gymma", 27, 6, key=named, grid_observation=False)
                self.assertEqual(vector.tokenizer.indices[0, 0].tolist(), [9, 10, 11])
                torch.testing.assert_close(override.tokenizer.indices, vector.tokenizer.indices)
                torch.testing.assert_close(registered.tokenizer.indices, grid.tokenizer.indices)
                self.assertEqual(grid.tokenizer.indices[0, 0].tolist(), [4, 13, 22])
                self.assertEqual(grid.tokenizer.offsets[0, 1].tolist(), [-1, -1])
                self.assertEqual(grid.tokenizer.offsets[0, 8].tolist(), [1, 1])
                x = torch.zeros(6, 1, 27)
                x[0, 0, [4, 9, 26]] = 1
                _, valid = grid.tokenizer(x)
                self.assertEqual(valid[0].nonzero().flatten().tolist(), [0, 1, 8])
                self.assertEqual(valid[1].sum().item(), 1)
                with self.assertRaisesRegex(ValueError, "spatial width"):
                    _agent("gymma", 27, 6, key=named, sight=2)

    def test_warehouse_image_features_belong_only_to_self(self) -> None:
        """Gather overlapping channels in the local, possibly rotated image.

        Returns:
            None. The feature prefix follows Gymnasium's sorted dictionary
            order. Every other token uses only its own cell's channel values.
        """
        for version, features in ((1, 7), (2, 6)):
            for mode, prefix in (("img", 0), ("imgdict-Nd", features)):
                with self.subTest(version=version, mode=mode):
                    key = f"rware:rware-{mode}-tiny-2ag-hard-v{version}"
                    width = prefix + 45
                    agent = _agent("gymma", width, 2, key=key)
                    tokens = agent.tokenizer
                    centers = [prefix + 9 * i + 4 for i in range(5)]
                    self.assertEqual(tokens.indices[0, 0].tolist(), centers + list(range(prefix)))
                    last = [prefix + 9 * i + 8 for i in range(5)]
                    self.assertEqual(tokens.indices[0, -1].tolist(), last + [width] * prefix)
                    x = torch.zeros(2, 1, width)
                    x[0, 0, last[:3]] = 1
                    _, visible = tokens(x)
                    self.assertEqual(visible[0].nonzero().flatten().tolist(), [0, 8])
                    if prefix:
                        before, _ = tokens(x)
                        x[0, 0, prefix - 1] = 1
                        after, _ = tokens(x)
                        self.assertFalse(torch.equal(before[0, 0], after[0, 0]))
                        torch.testing.assert_close(before[:, 1:], after[:, 1:])

    def test_large_spatial_views_keep_every_cell_with_bounded_attention(self) -> None:
        """Verify centered patch offsets, their zero padding and the attention bound.

        Returns:
            None. Every local value enters exactly once, including far corners.
            The learned projection distinguishes positions inside each patch.
        """
        for side in (7, 9, 11, 39):
            with self.subTest(side=side):
                width = 3 * side**2
                key = "lbforaging:Foraging-grid-19x19-2p-3f-coop-v3"
                agent = _agent("gymma", width, 2, key=key, sight=side // 2)
                tokens = agent.tokenizer
                self.assertLessEqual(tokens.slots, 49)
                indices = tokens.indices[0]
                actual = indices[indices != width].sort().values
                torch.testing.assert_close(actual, torch.arange(width))
                middle = side**2 // 2
                area = indices.size(1) // 3
                self.assertEqual(indices[0, area // 2].item(), middle)
                if side == 11:
                    self.assertEqual(tokens.offsets[0, 1].tolist(), [-6, -6])
                    self.assertEqual(indices[1, :9].tolist(), [width] * 8 + [0])
                    self.assertEqual(indices[-1, 0].item(), side**2 - 1)

                x = torch.zeros(2, 1, width)
                x[0, 0, [0, middle, width - 1]] = 1
                _, valid = tokens(x)
                self.assertEqual(valid[0].nonzero().flatten().tolist(), [0, 1, tokens.slots - 1])
                self.assertEqual(valid[1].sum().item(), 1)

    def test_spatial_learner_updates_keep_observers_independent(self) -> None:
        """Train UPDeT on flattened sensor views through its normal rollout schema.

        Returns:
            None. A local change affects that agent's action values and memory,
            and a learner update changes the projection with finite gradients.
        """
        for key, width in (
            ("lbforaging:Foraging-grid-5s-11x11-2p-2f-coop-v3", 363),
            ("rware:rware-img-tiny-2ag-hard-v1", 45),
            ("rware:rware-imgdict-tiny-2ag-hard-v2", 51),
        ):
            with self.subTest(key=key):
                args = small_args(
                    "updet",
                    env="gymma",
                    env_args={"key": key},
                    n_agents=2,
                    unit_dim=width,
                    state_shape=2 * width,
                    episode_limit=2,
                )
                info = {"obs_shape": width, "state_shape": 2 * width, "n_actions": args.n_actions}
                scheme, groups, prep = build_episode_scheme(args, info)
                batch = buffers.EpisodeBatch(scheme, groups, 2, 3, preprocess=prep)
                views = torch.zeros_like(batch["obs"])
                views[..., -1] = 1
                batch.update(
                    {
                        "obs": views,
                        "state": views.flatten(2),
                        "actions": torch.zeros_like(batch["actions"]),
                        "avail_actions": torch.ones_like(batch["avail_actions"]),
                        "reward": torch.randn_like(batch["reward"]),
                        "terminated": torch.zeros_like(batch["terminated"]),
                    }
                )
                mac, learner, _ = make_learner(args, batch.scheme, groups)
                agent = mac.agent
                x = views[0, 0].unsqueeze(1)
                hidden = agent.init_hidden().expand(2, 1, -1)
                with torch.no_grad():
                    before, memory = agent(x, hidden)
                    changed = x.clone()
                    changed[1, 0, -1] = 0
                    after, updated = agent(changed, hidden)
                for first, second in ((before, after), (memory, updated)):
                    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
                    self.assertFalse(torch.equal(first[1], second[1]))

                weight = agent.tokenizer.project.weight
                old = weight.detach().clone()
                learner.train(batch, 10, 0)
                self.assertTrue(torch.isfinite(weight.grad).all())
                self.assertTrue(torch.isfinite(weight).all())
                self.assertFalse(torch.equal(old, weight))

    def test_warehouse_sensor_radius_follows_registration_and_override(self) -> None:
        """Check larger RWARE grids and the precedence of a direct sensor override.

        Returns:
            None. The prefix contains only self and the observer's message.
            Corner robots and the central shelf keep their true offsets.
        """
        for version, prefix in ((1, 28), (2, 8)):
            key = f"rware:rware-2s-tiny-8h-2ag-easy-v{version}"
            for radius, options in ((2, {}), (1, {"sensor_range": 1})):
                with self.subTest(version=version, radius=radius):
                    cells = (2 * radius + 1) ** 2
                    width = prefix + 9 * cells
                    agent = _agent("gymma", width, 2, key=key, msg_bits=2, **options)
                    tokens = agent.tokenizer
                    self.assertEqual(tokens.slots, 2 * cells)
                    self.assertEqual(tokens.offsets[0, 1].tolist(), [-radius, -radius])
                    self.assertEqual(tokens.offsets[0, -2].tolist(), [radius, radius])
                    center = prefix + 9 * (cells // 2)
                    expected = list(range(prefix)) + [center + 5, center + 6]
                    self.assertEqual(tokens.indices[0, 0].tolist(), expected)
                    underfoot = tokens.indices[0, cells, :2].tolist()
                    self.assertEqual(underfoot, [center + 7, center + 8])

                    x = torch.zeros(2, 1, width)
                    x[0, 0, [prefix, center + 7, width - 9]] = 1
                    _, visible = tokens(x)
                    active = visible[0].nonzero().flatten().tolist()
                    self.assertEqual(active, [0, 1, cells, 2 * cells - 2])
                    self.assertEqual(visible[1].sum().item(), 1)

    def test_warehouse_message_bits_belong_to_robot_tokens(self) -> None:
        """Verify both RWARE prefixes when each local sensor has two message bits.

        Returns:
            None. A message reaches the correct robot token without making a
            missing shelf visible or exposing another observer's private row.
        """
        for version, prefix in ((1, 28), (2, 8)):
            with self.subTest(version=version):
                key = f"rware:rware-tiny-2ag-hard-v{version}"
                width = prefix + 9 * 9
                agent = _agent("gymma", width, 2, key=key, msg_bits=2)
                indices = agent.tokenizer.indices[0]
                own = prefix + 4 * 9 + 5
                self.assertEqual(indices[0, prefix : prefix + 2].tolist(), [own, own + 1])
                self.assertEqual(indices[1, :7].tolist(), list(range(prefix, prefix + 7)))
                self.assertEqual(indices[2, :2].tolist(), [prefix + 7, prefix + 8])
                x = torch.zeros(2, 1, width)
                x[0, 0, [prefix, prefix + 5, prefix + 6]] = 1
                _, mask = agent.tokenizer(x)
                self.assertEqual(mask.sum(1).tolist(), [2, 1])
                self.assertTrue(mask[0, 1])

    def test_warehouse_and_pressure_plate_cells(self) -> None:
        """Check relative cell order, overlapping entities and the different RWARE prefixes."""
        for version, width in ((1, 91), (2, 71)):
            key = f"rware:rware-tiny-2ag-hard-v{version}"
            agent = _agent("gymma", width, 2, key=key)
            x = torch.zeros(2, 1, width)
            start = width - 63
            x[0, 0, start] = 1
            x[0, 0, start + 5] = 1
            x[0, 0, start + 4 * 7 + 5] = 1
            _, mask = agent.tokenizer(x)
            self.assertEqual(mask.sum(1).tolist(), [4, 1])
            self.assertEqual(agent.tokenizer.offsets[0, 1].tolist(), [-1, -1])
            self.assertEqual(agent.tokenizer.offsets[0, 9].tolist(), [0, 0])

        agent = _agent("pressureplate", 102, 4)
        x = torch.zeros(4, 1, 102)
        x[0, 0, [0, 12, 25, 37, 51, 99]] = 1
        _, valid = agent.tokenizer(x)
        self.assertEqual(valid[0].nonzero().flatten().tolist(), [0, 1, 2, 24])
        self.assertEqual(agent.tokenizer.indices[0, 0].tolist(), [100, 101, 37, 62, 87])
        self.assertEqual(agent.tokenizer.offsets[0, 24].tolist(), [2, 2])

    def test_kitchen_objects_and_pots_keep_their_owner(self) -> None:
        """Identify held soup counts, present pots and positions in the two chef records."""
        agent = _agent("overcooked", 96, 2)
        x = torch.zeros(2, 1, 96)
        x[0, 0, [16, 22, 46 + 8, 46 + 32]] = 1
        _, valid = agent.tokenizer(x)
        self.assertEqual(valid[0].nonzero().flatten().tolist(), [0, 4, 7, 9, 10, 17])
        self.assertEqual(agent.tokenizer.indices[0, 0, -2:].tolist(), [94, 95])
        self.assertEqual(agent.tokenizer.indices[0, 9, -2:].tolist(), [92, 93])

    def test_front_cell_and_flickering_target(self) -> None:
        """Keep zero coordinates visible and distinguish both target encodings and box sizes."""
        boxes = _agent("boxpushing", 5, 2)
        x = torch.tensor([[[1, 0, 0, 0, 1]], [[0, 1, 0, 0, 0]]], dtype=torch.float32)
        _, valid = boxes.tokenizer(x)
        self.assertEqual(
            valid.tolist(), [[True, True, False, False, True], [True, False, True, False, False]]
        )
        for one_hot, width in ((False, 4), (True, 72)):
            target = _agent("capturetarget", width, 2, obs_one_hot=one_hot)
            x = torch.zeros(2, 1, width)
            if one_hot:
                x[0, 0, 36] = 1
            else:
                x[1, 0, 2:] = -1
            _, valid = target.tokenizer(x)
            self.assertEqual(valid.tolist(), [[True, True], [True, False]])

    def test_visual_rollout_replay_and_updates(self) -> None:
        """Local boxes survive replay and learn with both pixel and frozen observations."""
        key = "cooperative_pong_v5"
        for pixels in (True, False):
            with self.subTest(pixels=pixels):
                shape = (3, 40, 44) if pixels else 16
                state = (2, *shape) if pixels else 32
                args = small_args(
                    "updet",
                    env="pettingzoo",
                    env_args={"key": key, "trainable_cnn": pixels},
                    unit_dim=shape,
                    state_shape=state,
                    cnn_features_dim=8,
                    episode_limit=2,
                )
                info = {
                    "obs_shape": shape,
                    "state_shape": state,
                    "n_actions": args.n_actions,
                    "image_layout": "pixels" if pixels else "features",
                    "updet_boxes": (len(VISUAL_ENTITIES[key]), 5),
                }
                scheme, groups, prep = build_episode_scheme(args, info)
                batch = buffers.EpisodeBatch(scheme, groups, 2, 3, preprocess=prep)
                boxes = torch.randint(0, 255, batch["updet_boxes"].shape, dtype=torch.uint8)
                boxes[..., 4] = 255
                batch.update(
                    {
                        "obs": torch.randint(0, 256, batch["obs"].shape).to(batch["obs"].dtype),
                        "updet_boxes": boxes,
                        "actions": torch.zeros_like(batch["actions"]),
                        "avail_actions": torch.ones_like(batch["avail_actions"]),
                        "reward": torch.randn_like(batch["reward"]),
                        "terminated": torch.zeros_like(batch["terminated"]),
                    }
                )
                replay = buffers.ReplayBuffer(
                    scheme, groups, 2, 3, preprocess=prep, burn_in_period=0
                )
                replay.insert_episode_batch(batch)
                sample = replay[:2]
                torch.testing.assert_close(sample["updet_boxes"], boxes)
                mac, learner, _ = make_learner(args, sample.scheme, groups)
                mac.init_hidden(2)
                before = mac.forward(sample, 0).detach()
                sample["updet_boxes"][0, 0, 1] = 0
                mac.init_hidden(2)
                after = mac.forward(sample, 0).detach()
                torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)
                self.assertFalse(torch.equal(before[0, 1], after[0, 1]))
                weight = mac.agent.tokenizer.box.weight
                old = weight.detach().clone()
                learner.train(sample, 10, 0)
                self.assertTrue(torch.isfinite(weight.grad).all())
                self.assertFalse(torch.equal(old, weight))

    def test_cooperative_games_use_only_local_pixels(self) -> None:
        """Attribute sprites to their observer and leave absent agents and hidden views empty."""
        agents = ["first_0", "second_0"]
        for key, own, partner in (
            ("space_invaders_v2", (50, 132, 50), (162, 134, 56)),
            ("entombed_cooperative_v3", (197, 124, 238), (232, 232, 74)),
        ):
            frame = np.zeros((210, 160, 3), dtype=np.uint8)
            frame[182:188, 48:53] = own
            frame[:8, 20:30] = partner  # A HUD glyph is not a visible partner.
            other = frame.copy()
            other[182:188, 100:105] = partner
            if key == "space_invaders_v2":
                frame[60:65, 20:26] = (134, 134, 29)
                frame[60:65, 40:46] = (134, 134, 29)
            else:
                frame[60:65, 20:46] = (180, 90, 90)
            records = local_boxes(key, agents, {"second_0": other, "first_0": frame})
            self.assertEqual(records[:, :2, 4].tolist(), [[255, 0], [255, 255]])
            self.assertEqual(np.count_nonzero(records[0, 2:, 4]), 2 if "invaders" in key else 1)
            self.assertFalse(local_boxes(key, agents, {"first_0": frame})[1].any())

        pong = np.zeros((280, 480, 3), dtype=np.uint8)
        pong[20:60, :10] = pong[50:100, -10:] = pong[120:130, 180:190] = 255
        names = ["paddle_0", "paddle_1"]
        records = local_boxes("cooperative_pong_v5", names, dict.fromkeys(names, pong))
        self.assertEqual(records[:, :, 4].sum(), 6 * 255)
        np.testing.assert_array_equal(records[0, 0], records[1, 1])

        crop = np.full((457, 120, 3), 255, dtype=np.uint8)
        crop[:, :40] = (68, 76, 77)
        crop[-20:, 51:69] = crop[-30:, 91:109] = (65, 159, 221)
        crop[100:120, 70:90] = (65, 159, 221)
        records = local_boxes("pistonball_v6", ["piston_0"], {"piston_0": crop})
        self.assertEqual(records[0, :, 4].tolist(), [255, 255, 0, 255])
        self.assertLess(records[0, 3, 1], records[0, 0, 1])

    def test_moving_shields_saucer_and_cannon_crossing_hud(self) -> None:
        """Track playfield objects at HUD and lane boundaries using the local frame alone."""
        key = "space_invaders_v2"
        agents = ["second_0"]
        frame = np.zeros((210, 160, 3), dtype=np.uint8)
        frame[12:20, 150:157] = (151, 25, 122)
        frame[185:195, 84:96] = (162, 134, 56)
        for left in (51, 83, 115):
            frame[157:175, left : left + 8] = (181, 83, 40)
        frame[157:175, 54:56] = 0
        records = local_boxes(key, agents, {"second_0": frame})[0]
        self.assertEqual(records[:6, 4].tolist(), [0, 0, 255, 255, 255, 255])
        self.assertEqual(len(set(records[3:6, 2].tolist())), 1)
        frame[185:195, 84:96] = 0
        frame[185:195, 85:92] = (162, 134, 56)
        records = local_boxes(key, agents, {"second_0": frame})[0]
        self.assertEqual(records[0, 4], 255)

    def test_other_pettingzoo_games_keep_their_opaque_observation(self) -> None:
        """Non-cooperative tasks never require or consume an additional visual record."""
        agent = _agent("pettingzoo", 8, 2, key="rps_v2")
        self.assertFalse(agent.tokenizer.has_objects)
        q, _ = agent(torch.ones(2, 1, 8), agent.init_hidden().expand(2, 1, -1))
        self.assertTrue(torch.isfinite(q).all())
