"""Exercise shipped configs without test-only fallbacks for learner settings."""

import unittest
from types import SimpleNamespace
from unittest import mock

import pyro
import torch
import yaml

from tests.test_prioritized_replay import ROOT, buffers, make_data, make_learner


def configured_args(name, **overrides):
    values = yaml.safe_load((ROOT / 'pymarlzooplus/config/default.yaml').read_text(encoding='utf-8'))
    values.update(yaml.safe_load((ROOT / ('pymarlzooplus/config/algs/' + name + '.yaml')).read_text(encoding='utf-8')))
    # Environment-provided dimensions and small CPU buffers. In particular, do
    # not inject hidden_dim, optimizer options, or normalization defaults here.
    values.update(n_agents=2, n_actions=3, state_shape=6, unit_dim=3,
                  batch_size=3, batch_size_run=3, buffer_size=16, episode_limit=4,
                  device='cpu', device_cnn_modules='cpu', use_cuda=False,
                  use_cuda_cnn_modules=False, emdqn_buffer_size=64)
    values.update(overrides)
    return SimpleNamespace(**values)


class TestAlgorithmConfigs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tearDown(self):
        pyro.clear_param_store()

    def test_every_shipped_config_constructs_its_components(self):
        paths = sorted((ROOT / 'pymarlzooplus/config/algs').glob('*.yaml'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(algorithm=path.stem):
                pyro.clear_param_store()
                pyro.set_rng_seed(12)
                args = configured_args(path.stem)
                scheme, groups, _, _ = make_data(args)
                _, learner, _ = make_learner(args, scheme, groups)
                if path.stem in {'cds', 'qplex', 'emc', 'maser', 'maven', 'magic'}:
                    optimizer = learner.optimiser
                    self.assertIsInstance(optimizer, torch.optim.RMSprop)
                    self.assertEqual(optimizer.defaults['alpha'], 0.97 if path.stem == 'magic' else 0.99)
                    self.assertEqual(optimizer.defaults['eps'], 0.000001 if path.stem == 'magic' else 0.00001)
                elif path.stem in {'mat_dec', 'commformer'}:
                    self.assertIsInstance(learner.optimizer, torch.optim.Adam)
                    self.assertEqual(learner.optimizer.defaults['eps'], 0.00001)

    def test_canonical_transformer_options_reach_real_updates(self):
        for name in ['mat_dec', 'commformer']:
            with self.subTest(algorithm=name):
                torch.manual_seed(12)
                args = configured_args(name, optim_eps=0.00003, grad_norm_clip=0.7,
                                       epochs=2, eps_clip=0.15)
                scheme, groups, batch, _ = make_data(args)
                mac, learner, _ = make_learner(args, scheme, groups)
                rollout_scheme = {key: value for key, value in scheme.items() if key != 'filled'}
                rollout_scheme.update(values={'vshape': (1,), 'group': 'agents'},
                                      log_probs={'vshape': (1,), 'group': 'agents'})
                rollout = buffers.EpisodeBatch(rollout_scheme, groups, batch.batch_size, batch.max_seq_length)
                for key in batch.scheme:
                    rollout[key].copy_(batch[key])
                batch = rollout
                before = [p.detach().clone() for p in mac.parameters()]
                self.assertEqual(learner.optimizer.defaults['eps'], 0.00003)
                self.assertEqual(learner.eps_clip, 0.15)
                with mock.patch.object(learner, 'ppo_update', wraps=learner.ppo_update) as update, \
                        mock.patch.object(torch.nn.utils, 'clip_grad_norm_',
                                          wraps=torch.nn.utils.clip_grad_norm_) as clip:
                    learner.train(batch, t_env=10, episode_num=0)
                self.assertEqual(update.call_count, 2)
                self.assertEqual(clip.call_count, 2)
                self.assertTrue(all(call.args[1] == 0.7 for call in clip.call_args_list))
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, mac.parameters())))
                self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))

    def test_magic_uses_canonical_optimizer_and_value_loss_options(self):
        torch.manual_seed(12)
        args = configured_args('magic', optim_alpha=0.88, optim_eps=0.00003,
                               value_loss_coef=0.37, grad_norm_clip=0.7)
        scheme, groups, batch, _ = make_data(args)
        mac, learner, _ = make_learner(args, scheme, groups)
        before = [p.detach().clone() for p in mac.parameters()]
        self.assertEqual(learner.optimiser.defaults['alpha'], 0.88)
        self.assertEqual(learner.optimiser.defaults['eps'], 0.00003)
        with mock.patch.object(torch.nn.utils, 'clip_grad_norm_',
                               wraps=torch.nn.utils.clip_grad_norm_) as clip:
            learner.train(batch, t_env=10, episode_num=0)
        clip.assert_called_once()
        self.assertEqual(clip.call_args.args[1], 0.7)
        stats = learner.logger.stats
        self.assertAlmostEqual(stats['loss'], stats['action_loss'] + 0.37 * stats['value_loss'], places=5)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, mac.parameters())))
        self.assertTrue(all(torch.isfinite(p).all() for p in mac.parameters()))


if __name__ == '__main__':
    unittest.main()
