# Algorithm and component tests

The fast CPU suite uses real PyTorch models, optimizers, replay buffers, and runner
loops. Optional simulator imports are bypassed by the fixtures; algorithm components
are not mocked. Tests use small deterministic batches and assert numerical behavior,
gradients, parameter changes, action availability, and checkpoint restoration.

## Run locally

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tests/requirements-core.txt
python -m tests.run_core_tests
```

This setup supports core development on Python 3.11 and 3.12 without optional
simulators. It does not imply that `pip install -e .` or all environments work on
3.12: the full dependency probe failed on Pygame 2.3.0 from the pinned PettingZoo
1.24.3 extras. See the [Python compatibility notes](../README.md#python-compatibility).

Run one algorithm independently, or list the configurations used by both tests and CI:

```bash
python -m unittest tests.test_algorithm_matrix.Test_qmix -v
python -m tests.algorithm_catalog
```

The catalog discovers every YAML file in `pymarlzooplus/config/algs` (currently 30)
and also includes the registered QTRAN learner, whose legacy configuration lives in
the existing replay test fixture. Adding a YAML configuration automatically adds
action-selection, learning, and checkpoint cases and a corresponding CI matrix job.
The registry inventory checks also fail if a controller, agent, learner, critic, or
mixer is added without a behavioral case.

## Coverage map

| Parts | Main tests and assertions |
| --- | --- |
| All algorithms | `test_algorithm_matrix`: masked train/evaluation actions, finite policy gradients and logged losses, real parameter updates, all core optimizer weights/state restored, resumed learning |
| Controllers and agents | Algorithm matrix covers all 12 controller and 10 agent registrations; `test_network_components` additionally checks recurrence and independent non-shared parameters/gradients |
| Critics | All 13 registered critics update from real losses; full-sequence versus timestep evaluation, COMA counterfactual action exclusion, intrinsic-critic gradients |
| Mixers | All 6 mixer modules, supported hypernetwork depths, VDN additivity, QMIX/MAVEN monotonicity, QPLEX value/advantage contracts, Qatten masking and diagnostics, both QTRAN architectures and sizes |
| Target networks | Hard updates across all target-bearing learners, soft actor/critic/mixer updates, independent parameter storage, no target gradients |
| Exploration and auxiliary models | EOI identity/value networks and complete transition batches; MAVEN skill policy; CDS predictors and optimizers; ICES divergence convention, world models, intrinsic rewards, Pyro isolation, and resumed updates |
| Buffers and data | EpisodeBatch transforms/slices, replay wraparound/burn-in, PER distributions/weights/priorities, EMC memory lookup/eviction, terminal and padding masks |
| Selectors and normalization | All 3 selectors, ICES intrinsic/evaluation policies, exploration schedules, streaming population moments, PopArt normalization and checkpoint state |
| Runners | Production episode/parallel loops and worker protocol, uneven episode lengths, evaluation counters, terminal versus time-limit bootstrapping, on-policy statistics consumed by real learners |
| Images and utilities | Existing image tests exercise every shipped algorithm with raw pixels and trainable CNNs; shared torch helpers have numerical, gradient, and device-contract tests |

`test_training_regressions`, `test_checkpoint_regressions`, `test_prioritized_replay`,
`test_proportional`, `test_algorithm_configs`, `test_ices_explorer`,
`test_image_observations`, and `test_torch_utils` remain part of the full suite.

## Workflows and reports

- **Algorithm contracts** creates an independent job for each discovered algorithm.
  It runs on pull requests, pushes to `main`, and manual dispatch, with at most eight
  algorithm jobs running concurrently.
- **Algorithm components and regression tests** runs the complete CPU suite and
  uploads HTML and XML branch-coverage reports on Python 3.11 and 3.12, including
  reports from failing runs. Artifact names include the Python version.
- **Tests for ICES algo** and **Tests for MAGIC algo** run the full training-framework
  simulator suite, like the MAVEN workflow, using Python 3.8.18. They run on every
  pull request to `main`, every push to `main`, and manual dispatch. The existing
  ICES explorer regression workflow continues to cover its focused component tests.
- The Python 3.8–3.11 environment API workflows and algorithm training workflows
  retain their existing Python versions. Python 3.12 coverage is limited to the
  core suite until the full simulator dependency stack is upgraded and validated.

The individual `test_algo_*.yml` workflows call `test_training_framework.yml` for
shared simulator setup. Each algorithm still runs in a separate Python process;
existing algorithm order, environment filters, and headless settings are retained.

## Shared component contracts

The public experiment API, registries, runner/controller/learner methods, and
`EpisodeBatch` remain the integration points. Common implementation details live
inside the existing package directories:

- `utils/rl_utils.py` supplies n-step returns, masked GAE, and advantage statistics.
  The existing terminal, padding, final-bootstrap, and normalization conventions
  remain explicit arguments; each learner retains its own policy objective.
- `utils/learner_utils.py` contains the common A2C/PPO value-critic update.
  `utils/checkpoint_utils.py` shares state-file handling and hard target copies;
  learners retain their update schedules and checkpoint filenames.
- `components/data_processing/agent_inputs.py` builds local policy features and
  their declared widths. MAT and CommFormer share `TransformerController`, while
  their registered classes retain their existing public method signatures.
- Non-shared critics use registered `ModuleList` children. New `state_dict()`
  exports use normal PyTorch mappings (`critics.0...`); `load_state_dict()` also
  accepts the legacy list of agent states. Existing checkpoint files remain readable.
- `utils/exploration_utils.py` adapts each external explorer at its original
  training stage. MAVEN runs after collection, EOI before the policy update, and
  ICES afterward. EMC episodic-memory updates stay explicit in `run.py`.
- `utils/training_utils.py` declares the shared episode fields, agent groups, and
  action preprocessing. Import these helpers from their utility modules; the old
  `components` helper files have been removed.
- Auxiliary MAVEN and ICES networks live in `modules/auxiliary`; their original
  import paths remain available. Environment factories load the selected backend
  when constructed, and importing the public package no longer starts loading
  experiment or simulator dependencies.

`test_modular_components` covers legacy critic checkpoints, normal PyTorch module
traversal, return-estimator boundaries, feature construction, real training-loop
explorer ordering, and fresh-process imports without optional simulator packages.

Generate the same coverage reports locally:

```bash
python -m coverage run --rcfile=tests/coverage.ini -m tests.run_core_tests
python -m coverage report --rcfile=tests/coverage.ini
python -m coverage html --rcfile=tests/coverage.ini
python -m coverage xml --rcfile=tests/coverage.ini
```

The reports identify untested lines and branches; covering every registered component
does not imply 100% branch coverage or validate convergence on research benchmarks.
The fast suite runs on CPU. Runner protocol tests use threads with real pipes and
bounded waits; existing simulator workflows cover actual subprocess startup and
environment integration. CUDA execution still requires a GPU-equipped environment.
