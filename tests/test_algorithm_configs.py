from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pyro
import torch
import yaml

from tests.test_ices_explorer import EXPLORERS
from tests.test_prioritized_replay import ROOT, Logger, buffers, make_data, make_learner


def configured_args(name: str, **overrides: Any) -> SimpleNamespace:
    """Merge the shipped defaults and selected algorithm YAML with focused test overrides.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        overrides (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.

    Returns:
        SimpleNamespace: Merge the shipped defaults and selected algorithm YAML with focused
            test overrides.
    """
    values = yaml.safe_load(
        (ROOT / "pymarlzooplus/config/default.yaml").read_text(encoding="utf-8")
    )
    values.update(
        yaml.safe_load(
            (ROOT / ("pymarlzooplus/config/algs/" + name + ".yaml")).read_text(encoding="utf-8")
        )
    )
    # Environment-provided dimensions and small CPU buffers. In particular, do
    # not inject hidden_dim, optimizer options, or normalization defaults here.
    values.update(
        n_agents=2,
        n_actions=3,
        state_shape=6,
        unit_dim=3,
        batch_size=3,
        batch_size_run=3,
        buffer_size=16,
        episode_limit=4,
        device="cpu",
        device_cnn_modules="cpu",
        use_cuda=False,
        use_cuda_cnn_modules=False,
        emdqn_buffer_size=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestAlgorithmConfigs(unittest.TestCase):
    """Check that shipped algorithm settings construct components and reach real optimization
    paths.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Limit PyTorch to one CPU thread for these component tests.

        Returns:
            None: No value is returned.
        """
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        """Release per-test resources and reset mutable runtime state before the next test.

        Returns:
            None: No value is returned.
        """
        pyro.clear_param_store()

    def test_every_shipped_config_constructs_its_components(self) -> None:
        """Verify every shipped config constructs its components.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        paths = sorted((ROOT / "pymarlzooplus/config/algs").glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(algorithm=path.stem):
                pyro.clear_param_store()
                pyro.set_rng_seed(12)
                args = configured_args(path.stem)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                if args.has_explorer and path.stem != "ices":
                    EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
                if path.stem in {"cds", "qplex", "emc", "maser", "maven", "magic"}:
                    optimizer = learner.optimiser
                    self.assertIsInstance(optimizer, torch.optim.RMSprop)
                    self.assertEqual(
                        optimizer.defaults["alpha"], 0.97 if path.stem == "magic" else 0.99
                    )
                    self.assertEqual(
                        optimizer.defaults["eps"], 0.000001 if path.stem == "magic" else 0.00001
                    )
                elif path.stem in {"mat_dec", "commformer"}:
                    self.assertIsInstance(learner.optimizer, torch.optim.Adam)
                    self.assertEqual(learner.optimizer.defaults["eps"], 0.00001)

    def test_canonical_transformer_options_reach_real_updates(self) -> None:
        """Verify canonical transformer options reach real updates.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        for name in ["mat_dec", "commformer"]:
            with self.subTest(algorithm=name):
                torch.manual_seed(12)
                args = configured_args(
                    name, optim_eps=0.00003, grad_norm_clip=0.7, ppo_epochs=2, ppo_clip_epsilon=0.15
                )
                scheme, groups, batch, _ = make_data(args)
                mac, learner, _ = make_learner(args, scheme, groups)
                rollout_scheme = {key: value for key, value in scheme.items() if key != "filled"}
                rollout_scheme.update(
                    values={"vshape": (1,), "group": "agents"},
                    log_probs={"vshape": (1,), "group": "agents"},
                )
                rollout = buffers.EpisodeBatch(
                    rollout_scheme, groups, batch.batch_size, batch.max_seq_length
                )
                for key in batch.scheme:
                    rollout[key].copy_(batch[key])
                batch = rollout
                before = [p.detach().clone() for p in mac.parameters()]
                self.assertEqual(learner.optimizer.defaults["eps"], 0.00003)
                self.assertEqual(learner.eps_clip, 0.15)
                with (
                    mock.patch.object(learner, "ppo_update", wraps=learner.ppo_update) as update,
                    mock.patch.object(
                        torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
                    ) as clip,
                ):
                    learner.train(batch, t_env=10, episode_num=0)
                self.assertEqual(update.call_count, 2)
                self.assertEqual(clip.call_count, 2)
                self.assertTrue(all(call.args[1] == 0.7 for call in clip.call_args_list))
                self.assertTrue(
                    any(not torch.equal(old, new) for old, new in zip(before, mac.parameters()))
                )
                self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))

    def test_maven_bandit_updates_with_descriptive_config(self) -> None:
        """Verify maven bandit updates with descriptive config.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args("maven")
        scheme, groups, _, _ = make_data(args)
        explorer = EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
        states = torch.randn(args.batch_size, args.state_shape)
        skills = explorer.sample(states)
        self.assertEqual(skills.shape, (args.batch_size, args.num_latent_skills))
        before = [p.detach().clone() for p in explorer.policy.parameters()]
        explorer.train(states, skills, [1.0, 2.0, 3.0], t=10)
        self.assertEqual(explorer.buffer.maxlen, args.bandit_buffer_size)
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, explorer.policy.parameters()))
        )
        self.assertTrue(all(torch.isfinite(p).all() for p in explorer.policy.parameters()))

    def test_eoi_explorer_updates_and_overrides_actions(self) -> None:
        """Verify eoi explorer updates and overrides actions.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args(
            "eoi", eoi_batch_size=4, eoi_exploration_episode_prob=1.0, eoi_action_override_prob=1.0
        )
        scheme, groups, batch, _ = make_data(args)
        explorer = EXPLORERS[args.explorer](scheme, groups, args, args.episode_limit, Logger())
        modules = [explorer.eoi_net, explorer.ivf]
        before = [[p.detach().clone() for p in module.parameters()] for module in modules]
        explorer.train(batch[: args.batch_size])
        for old_parameters, module in zip(before, modules):
            self.assertTrue(
                any(
                    not torch.equal(old, new)
                    for old, new in zip(old_parameters, module.parameters())
                )
            )
            self.assertTrue(all(torch.isfinite(p).all() for p in module.parameters()))
        data = {
            "obs": [
                [batch["obs"][b, 0, a].numpy().copy() for a in range(args.n_agents)]
                for b in range(args.batch_size)
            ],
            "avail_actions": batch["avail_actions"][: args.batch_size, 0].numpy().copy(),
        }
        actions = torch.zeros(args.batch_size, args.n_agents, dtype=torch.long)
        explorer.select_actions(actions, t=0, test_mode=False, data=data)
        self.assertEqual(explorer.ivf_flag, [True] * args.batch_size)
        self.assertTrue(((actions >= 0) & (actions < args.n_actions)).all())

    def test_magic_uses_canonical_optimizer_and_value_loss_options(self) -> None:
        """Verify magic uses canonical optimizer and value loss options.

        Returns:
            None: Assertions raise if the expected behavior is violated.
        """
        torch.manual_seed(12)
        args = configured_args(
            "magic", optim_alpha=0.88, optim_eps=0.00003, value_loss_coef=0.37, grad_norm_clip=0.7
        )
        scheme, groups, batch, _ = make_data(args)
        mac, learner, _ = make_learner(args, scheme, groups)
        before = [p.detach().clone() for p in mac.parameters()]
        self.assertEqual(learner.optimiser.defaults["alpha"], 0.88)
        self.assertEqual(learner.optimiser.defaults["eps"], 0.00003)
        with mock.patch.object(
            torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
        ) as clip:
            learner.train(batch, t_env=10, episode_num=0)
        clip.assert_called_once()
        self.assertEqual(clip.call_args.args[1], 0.7)
        stats = learner.logger.stats
        self.assertAlmostEqual(
            stats["loss"], stats["action_loss"] + 0.37 * stats["value_loss"], places=5
        )
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, mac.parameters()))
        )
        self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))


if __name__ == "__main__":
    unittest.main()
