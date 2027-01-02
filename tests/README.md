# Algorithm and component tests

The fast CPU suite uses real PyTorch models, optimizers, replay buffers, and runner
loops. Optional simulator imports are bypassed by the fixtures; algorithm components
are not mocked. Tests use small deterministic batches and assert numerical behavior,
gradients, parameter changes, action availability, and checkpoint restoration.

## Test layout

Tests are grouped by the behavior they exercise. A folder can contain both CPU
checks and simulator integration checks; dependency requirements determine which
suite runs a module. The explicit core suite remains the fast entry point.

| Folder | Coverage |
| --- | --- |
| `algorithms/` | Algorithm configurations, learner updates, targets and checkpoints |
| `components/` | Networks, mixers, replay, normalization, selectors and explorers |
| `environments/` | Native/wrapped APIs, seeding, spaces and episode endings |
| `images/` | Pixel semantics, image encoders and observation layouts |
| `runners/` | Collection, worker failures and resource cleanup |
| `runtime/` | Startup, configuration, search, packaging and training entry points |
| `plotting/` | Metrics, aggregation, plotting and LaTeX output |
| `rendering/` | Display pixels, window ownership and renderer shutdown |
| `utilities/` | Numerical, timing and logging utilities |
| `infrastructure/` | Collection and workflow coverage contracts |
| `helpers/` | Shared fixtures and subprocess probes |
| `fixtures/` | Static test data |

Run individual tests by their full module path, for example
`python -m unittest tests.components.test_mixers -v`. Reusable fixtures belong in
`helpers/`; new file-based fixtures should use `tests.helpers.paths`. Add each new
module to the core list or its integration workflow. The repository's
[contributor instructions](../AGENTS.md#test-organization) define the placement and
workflow rules for future tests.

## Run locally

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tests/requirements-core.txt
python -m tests.run_core_tests
```

The same tests run on Python 3.8-3.14; separate test files for each Python
version are unnecessary. The compatibility workflow selects NumPy 1 below Python
3.13 and NumPy >=2.3.3,<2.4 on Python 3.13/3.14, with an additional NumPy 2 job on
Python 3.12. To reproduce a numerical stack, add `"numpy<2"` or `"numpy>=2,<2.4"`
to the requirements installation command; use `"numpy>=2.3.3,<2.4"` on Python
3.13/3.14. The upper bound avoids Waterworld's scalar-conversion error with NumPy
2.4 while retaining PettingZoo 1.24.3 unchanged. Full simulator
support requires the environment and rendering jobs as well as this core suite.

Run one algorithm independently, or list the configurations used by both tests and CI:

```bash
python -m unittest tests.algorithms.test_algorithm_matrix.Test_qmix -v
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
| Optimizers | `test_optimizers` covers Adam and RMSprop on every learner and auxiliary model. |
| Controllers and agents | Algorithm matrix covers all 12 controller and 10 agent registrations; `test_network_components` additionally checks recurrence and independent non-shared parameters/gradients |
| Critics | All 13 registered critics update from real losses; full-sequence versus timestep evaluation, COMA counterfactual action exclusion, intrinsic-critic gradients |
| Mixers | All 6 mixer modules, supported hypernetwork depths, VDN additivity, QMIX/MAVEN monotonicity, QPLEX value/advantage contracts, Qatten masking and diagnostics, both QTRAN architectures and sizes |
| Target networks | Hard updates across all target-bearing learners, soft actor/critic/mixer updates, independent parameter storage, no target gradients |
| Exploration and auxiliary models | EOI classifier, per-agent and team rewards, exploration overrides and intrinsic values, MAVEN skill policy; CDS predictors and optimizers; ICES divergence convention, world models, intrinsic rewards, Pyro isolation, and resumed updates |
| Buffers and data | EpisodeBatch transforms/slices, replay wraparound/burn-in, PER distributions/weights/priorities, EMC memory lookup/eviction, terminal and padding masks |
| Selectors and normalization | Both selectors, ICES intrinsic/evaluation policies, exploration schedules, streaming population moments, PopArt normalization and checkpoint state |
| Runners | Production episode/parallel loops, actual spawned-worker errors and bounded cleanup, uneven episode lengths, evaluation counters, terminal versus time-limit bootstrapping, on-policy statistics consumed by real learners |
| Images and utilities | Existing image tests exercise every shipped algorithm with raw pixels and trainable CNNs; shared torch helpers have numerical, gradient, and device-contract tests |
| Logging | `utilities/test_logger_utils` checks TensorBoard files, Sacred, W&B and Rich output. |
| Timing and table statistics | `utilities/test_time_utils`: resumed progress, no-progress boundaries and duration formatting; `plotting/test_latex_table_utils`: finite-score normalization, missing cells, ordering and non-mutating LaTeX output |
| Suite and CI wiring | `infrastructure/test_test_layout`: domain packages, executable coverage for every test module, resolvable module paths and reusable workflow inputs, Python-version parity |
| Sacred and experiment startup | `test_sacred_compatibility`: loader/error semantics, lazy imports, real configuration overrides, scalar metrics, captured output, saved results, QMIX checkpoint changes and environment cleanup |

`test_startup_seeding` runs the complete seed-resolution function with real Python,
NumPy and PyTorch RNGs and real proportional/uniform replay sampling. It checks
environment-seed precedence, absent/None/generated seeds, zero and 32-bit upper
bounds, unchanged caller configuration and thread validation before RNG mutation.
Different earlier seeds must produce identical draws, replay indices and importance
weights when the resolved seed matches. Only OS entropy and the training-launch
boundary are substituted; these tests do not start Sacred observers or simulators.
They run in every Python 3.8-3.14 core compatibility job.

Periodic evaluation tests check that Python, NumPy and PyTorch random streams resume
after both normal and interrupted evaluation. `test_checkpoint_evaluation` compares
sparse and frequent testing for QMIX, MADDPG and MAGIC. The training actions,
learned parameters and optimizer states must match exactly across schedules.
The full replay test restarts QMIX and MAVEN between evaluations, saves again
before the next test and restarts a second time. Evaluation steps, policy draws,
environment draws, actions and optimizer state must match uninterrupted training.

MAVEN's `evaluate_uniform_skills` tests compare ordinary evaluation with and without
the extra pass. Both runners draw one skill per episode and reuse it for all agents
at every step. Training and learned-skill sampling must match with the switch on or off.
Checkpoint evaluation gives each pass the full `test_nepisode` budget. Learned scores
use `test_*` and uniform scores use `test_uni_*`. The uniform pass writes its videos
and NumPy trajectories under `uniform_skills/` to keep ordinary recordings intact.
This follows the [original periodic evaluation](https://github.com/AnujMahajanOxf/MAVEN/blob/be975c5f80c74a17674d6b74905f15c8dc7175bf/maven_code/src/run.py#L193)
and the [runner's separate skill sampling flag](https://github.com/AnujMahajanOxf/MAVEN/blob/be975c5f80c74a17674d6b74905f15c8dc7175bf/maven_code/src/runners/parallel_runner.py#L118).

MAVEN's `bandit_log_prob_mode` tests compare gradients with an FP64 log-softmax
reference. The default `original` follows the authors' released skill policy.
Both modes agree at ordinary probabilities. The `logits` path also updates the
policy when a replayed skill falls below FP32 epsilon or its probability rounds
to zero. A checkpoint test compares the weights, optimizer state and seeded
skill draws across modes.

`test_cds_numerical_stability` checks CDS policy-diversity rewards against an independent
double-precision probability-space reference, including large finite Q-values that
underflow float32 probabilities. Real vector/image learner updates cover ordinary and
prioritized replay, termination and truncation, finite losses/gradients/optimizer state,
changed policy parameters, and detached target networks. These checks are included in
the Python 3.8-3.14 core matrix.

`test_qplex_action_masking` checks real vector/image QPLEX updates with `double_q=False`,
both with the QPLEX mixer and without a mixer. Known TD targets verify successor masks
that differ across agents and timesteps, truncation bootstrapping, true termination,
and the distinct online-selection behavior of double Q. The tests also check one
complete target-network unroll, finite gradients/optimizer state and actual policy
updates. They run in the Python 3.8-3.14 core matrix.

`test_maddpg_target_history` checks complete target-actor histories for shared and
non-shared MADDPG with vector/image observations and ordinary/prioritized replay.
It checks the default greedy one-hot targets and reconstructs soft Gumbel-Softmax
targets from seeded uniform draws. Both teammate settings keep hard actor actions.
Controlled real GRU weights distinguish the first action from successor actions;
independent TD targets verify truncation bootstrapping, true termination and padding.
Two production episode-runner rollouts verify that the final pre-reset observation
retains its episode's history while a complete environment reset starts a new batch
with zero hidden state. Replay updates also start fresh target histories. Checks
include feed-forward behavior, finite gradients/optimizer state and actual actor
and critic updates. They run in the Python 3.8-3.14 core matrix.

In `test_image_observations`, `test_strided_rollout_recomputes_from_coordinates`
checks saved pixel storage, inference, features and gradients against dense replay.
`test_policy_microbatches_bound_strided_pixel_copies` checks the backing storage of
CNN inputs and the pixels saved for backward across shared and independent policies,
UPDeT, EMC histories, ICES intrinsic networks and MAGIC with `replay_noise`.
`test_indexed_policy_rows_match_dense_histories` compares action values and recurrent
states with dense execution, including EMC prefixes and ICES's intrinsic policy.
`test_magic_retains_image_gradients_across_runner_writes` separately exercises the
live collection graph with checkpointing both enabled and disabled.
`test_transformer_ppo_bounds_pixel_copies_before_shuffling` checks MAT-Dec and
CommFormer on compact replay through full and shuffled PPO updates, including
separate model and graph episodes. `test_indexed_transformer_minibatches_match_dense_rows`
compares action log probabilities, values and CNN gradients against explicit pixel selection
with independent observation and state storage.
`test_replay_storage` passes NumPy integer counts and vector widths from simulator
metadata through episode allocation, replay insertion and sampling.
Its PPO budget tests check startup estimates for HAPPO,
MAT-Dec and CommFormer. They cover dense rows, indexed pixels, frozen features,
restored image borders, CPU and simulated CUDA placement, compressed replay and
suggested batch sizes. HAPPO cases compare full actor passes with padded recurrent
minibatches. CommFormer cases include separate graph episodes and TD targets.
For uncompressed CPU replay, both samplers must write compact pixels directly
into the ring across wraparound and preserve masks and terminal observations.
The tests also check frame order when only some parallel workers are active.
Replay tests simulate CUDA memory limits and check the peak across decoding,
transfer and learning. A full uniform sample shares the dense ring on its own
device. Tests retain the cost of a CUDA destination, partial or prioritized
gathers, compressed records and disk prefetch, and recheck suggested sizes
against the combined RAM and VRAM budget.
`test_mixer_microbatches_bound_strided_pixel_copies` measures live and target CNN
inputs in QMIX, both QPLEX variants and MAVEN, including the trajectory discriminator.
It preserves QMIX's outer frame groups even when the CNN limit splits each group.
`test_critic_microbatches_bound_strided_pixel_copies` covers shared and non-shared
MADDPG, COMA, IA2C, IPPO, MAA2C and MAPPO critics on trimmed episodes. These tests
check that private pixel copies fit the limit during training and recomputation,
replay stays unchanged and each live CNN receives an optimizer update.

`test_auxiliary_masks` checks Qatten attention penalties in CDS, EMC and QPLEX,
plus CDS local-Q regularization. Padding changes and storage trimming must preserve
two successive learner losses, gradients, parameters, optimizer moments and PER
priorities with unequal terminal/truncated episodes. Coverage includes vector inputs,
normalized RGB frames, raw 0-255 image padding, populated EMC memory and both replay
modes. Exact local-Q gradient and float64 attention oracles check valid-transition
denominators, unchanged agent/action/head scaling, importance weighting, zero weights,
empty attention masks and exclusion of final observation-only slots. A separate
learner check requires the attention penalty to contribute to the actual optimized
loss. Bootstrap observations remain available to target networks. These checks run
in every Python 3.8-3.14 core compatibility job.

`test_algorithm_configs` checks the width seen by each input LayerNorm. CommFormer
rejects scalar observations, MAT-Dec can append IDs, and a repeated scalar in the
critic alone is insufficient. HAPPO checks vector actor inputs and unaugmented
states independently. Startup and direct HAPPO construction allow appended
local vectors from frozen encoders and reject them for raw team image stacks.
The grid tests reject single-feature image projections
only where the transformer would lose the entire image signal.

`test_mat_critic_inputs` checks that MAT-DEC collection values match action evaluation
and prepared PPO minibatches before parameters change. Vector/raw-image cases cover
agent IDs and repeated local observations, joint-observation gradients, absent or
nonfinite current-action fields, finite actor/critic/CNN updates and optimizer state.
Collection uses one decoder pass per joint action. Greedy and sampled actions,
log probabilities and the next RNG state must match the per-agent reference
with and without action masks.
Configuration validation and direct controller construction both reject
`obs_last_action=True`; the critic has no previous-action input path.
Real parallel rollouts cover unequal lengths, true termination, time-limit bootstraps
from final pre-reset observations, and independent resets. A reference encoder checks
that only observations and enabled features enter LayerNorm, with no reserved action
columns, including image configurations without auxiliary scalar features. The algorithm
matrix also checks complete checkpoint restoration and resumed learning. Older MAT-DEC
checkpoints containing action-input columns do not match the reduced encoder dimensions.
These regressions run in the Python 3.8-3.14 core compatibility matrix.

`test_commformer_graphs` checks deterministic top-k collection and bootstrap graphs,
independently of stochastic training actions, with vector/raw-image observations and
both decentralized heads and autoregressive attention. Independent categorical draws
verify actions, log probabilities, availability masks and RNG consumption. Training
uses dense scores for 11 PPO batches by default, then samples sparse graphs.
The first 11 batches can update edges. Deterministic freezing takes precedence.
Tests cover sparsity rounding, integer relation lookup, shifted actions,
orthogonal initialization and policy gradients through the single shared CNN.
Terminal/truncated PPO updates check finite losses,
gradients, optimizer moments and parameter changes. Controlled gradients verify
model-only clipping by default, optional independent edge clipping, the global
off switch and separate pre-clipping norms averaged over each optimizer's steps.
Frozen graphs produce no edge update metric. Tests trace whole episodes through
unequal lengths, shuffled image minibatches and repeated edge epochs. They check
fraction rounding, inactive splits, independent advantage statistics and the
ValueNorm and PopArt updates. Hand-computed examples cover all combinations of
policy advantage, critic target and rollout allocation. Target tests trace exact
next-frame bootstraps, bounded CNN calls, soft updates across value scales and
hard-copy timing across empty batches and restores. `test_learning_boundaries`
traces both optimizers across minibatches, rollouts and restores. These checks
run in the Python 3.8-3.14 CPU matrix.

`test_package_metadata` executes the complete production setup script with real
setuptools and checks generated `PKG-INFO` and `requires.txt` in temporary source trees.
The bundled README and Unicode Markdown must survive native, cp1252, and UTF-8 file defaults
exactly, and UTF-8 requirement comments must decode before dependency parsing.
Package identity, Python bounds, content type, and dependency metadata are compared
across encodings. These tests require setuptools and run in the core matrix, plus
Windows Python 3.8/3.14 with UTF-8 mode disabled:

```bash
python -X utf8=0 -m unittest tests.runtime.test_package_metadata -v
```

Configuration YAML is UTF-8 across default, environment and algorithm presets,
search files/stdin, and plot configuration files. `test_config_encoding` loads the
supplied PettingZoo preset and literal Unicode values and paths under native and
cp1252 file defaults. It preserves API/CLI merge precedence, checks arguments in
real search children, and verifies all plot modes and home-directory expansion.
The focused checks require only Click and PyYAML. Parsing and merging run unchanged;
experiment execution and plotting are replaced at their call boundaries.
These tests belong to the Python 3.8-3.14 core matrix. Windows also runs them on
Python 3.8 and 3.14 with UTF-8 mode explicitly disabled:

```bash
python -X utf8=0 -m unittest tests.runtime.test_config_encoding -v
```

`test_output_paths` checks native TensorBoard/Sacred directory creation, including
namespaced environment IDs, forbidden Windows characters, device names, extensions,
Unicode, trailing spaces/dots, empty labels, and parent paths containing braces.
Complete production startup functions run with only external startup/logging
boundaries substituted; original configuration and metadata labels are asserted.
These standard-library checks belong to the Python 3.8-3.14 core matrix and the
Windows Python 3.8/3.14 job. They check finalization after successful runs,
training or plotting failures, and keyboard interrupts.

The core suite also uses PyTorch's `SummaryWriter` in `test_logger_utils`.
TensorBoard's event reader checks the saved tags, values and environment steps
for multiple experiments in one process. The tests verify that closing one
writer leaves the others active and that Sacred and W&B receive only the
metrics and steps intended for each backend. In-memory startup tests also
make the clients draw random numbers and check that Python, NumPy and PyTorch
retain their original states, including after a failed W&B connection.

With `learner_log_interval=0`, multiple reports of a metric at the same
environment step produce one mean and numbered values in all three backends.
`test_logger_utils` checks the saved events, Sacred routing and interrupted
groups. `test_training_regressions` exercises the training loop during replay
warm-up, repeated policy updates and alternating ICES world-model fits.

Output directory components use reversible percent escapes: `lbforaging:task`
becomes `lbforaging%3Atask`, and a literal percent becomes `%25`. Ordinary names and
Unicode retain their spelling. TensorBoard timestamps use `YYYYMMDD_HHMMSS_ffffff`.
Only newly generated directories use these names; existing outputs are not moved,
checkpoint filenames stay unchanged, and explicit checkpoint paths remain literal.

```bash
python -m unittest tests.runtime.test_output_paths -v
```

`test_search_launcher` checks the example's 144 settings across three seeds,
including both widths for each IQL variant and UPDeT. It verifies the plot order
after shuffling. Both `locally` and `single` check every distinct setting before
launching any children. The tests cover unknown keys in flat and nested overrides,
environment-specific arguments and incompatible algorithm settings.

PettingZoo tests check that trainable CNNs and single environments disable encoder
sharing before grid validation, device selection and worker creation. The Sacred
tests compare the saved settings with the inputs to W&B and training for CLI,
dictionary and Python API overrides. Runner tests also cover direct construction.

The launcher suite also exercises both search CLI commands with real subprocesses.
It checks indexed selection, seed expansion, paths and values containing spaces,
the active interpreter, concurrent-job limits, failure statuses, invalid arguments,
confirmation, plotting after success, and cleanup after launch errors or interruption.
Configuration handles close before a rejected invocation returns, including invalid
seed counts; YAML read from stdin leaves the caller's input open during execution.
The interruption fixture also starts an environment-worker stand-in that ignores
SIGTERM on POSIX, so the test verifies descendant cleanup and forced termination.
These tests run before the core suite in all eight Python/NumPy combinations and
belong to `tests.run_core_tests`. Windows additionally runs them on Python 3.8 and
3.14 to exercise path handling and native Windows job objects. Each training process
joins a private job before its first instruction executes. Closing the job stops
the whole tree, including workers left behind if the launcher exits abruptly.
Windows tests also verify merged output, handle cleanup and failed job assignment.

Search commands keep their existing `run ... single INDEX` and `run ... locally`
interface. `--seeds` and `--cpus` require positive integers; `single` indices are
zero-based positions in the expanded, optionally shuffled grid. `--cpus` limits
concurrent experiments, independently of each experiment's environment workers and
PyTorch threads. A local search completes its grid, reports failed indices and
returns a nonzero status if any child fails; automatic plotting then does not run.
The focused checks can also run with only Click and PyYAML installed:

```bash
python -m unittest tests.runtime.test_search_launcher -v
```

`test_training_regressions`, `test_checkpoint_regressions`, `test_prioritized_replay`,
`test_proportional`, `test_algorithm_configs`, `test_ices_explorer`,
`test_image_observations`, and `test_torch_utils` remain part of the full suite.

The Q, actor-critic and COMA learners accept `target_update_unit` for hard
copies. `test_network_components` checks episode and batch clocks and soft interpolation against
the actual optimized weights. `test_checkpoint_evaluation` restores parallel QMIX
between collections with two learner updates per collection. It checks when each
copy occurs, including a parallel batch that crosses a threshold. The episode
count is measured at collection start, as in PyMARL. The learner count advances
after each trained batch, as in EPyMARL. `test_checkpoint_regressions` checks
that a saved episode counter cannot be mistaken for an update counter.

`test_checkpoint_regressions` checks that missing targets, counters and auxiliary
optimizer files stop loading. Resuming training requires `episodes.txt` and, with
`save_replay_buffer: true`, a matching `replay_buffer.npz`. `test_replay_checkpoint`
checks the policy flag, storage layout, sampler and EMC memory index. Evaluation
skips both training-only files.

Each learner writes `checkpoint_metadata.json` in the same step directory as its
weights. The algorithm matrix checks the metadata for all presets and QTRAN.
`test_checkpoint_regressions` swaps two equally wide one-hot inputs in QMIX and
checks that both incompatible flags are reported before any tensor is loaded.
It also covers critic inputs, normalization, malformed metadata and changes to
execution settings. All learners require `checkpoint_metadata.json` in the
selected checkpoint directory. A missing file raises `FileNotFoundError` before
any tensor is read, even when Sacred saved a matching `config.json`.

The selected critic determines whether `obs_individual_obs` changes the input
layout. The tests check that centralized critics and MAT-Dec reject a changed
setting before loading weights. Local critics, CommFormer and MAGIC omit the
field and reject obsolete fields or older metadata versions. The same applies
to UPDeT and EOI with QMIX, which have no separate value critic. The grid
launcher rejects ineffective overrides before starting any experiment.

Model metadata v3 is mandatory for every load. Training checks the scenario,
reward settings, configured and effective horizon, and simulator options even
when replay is disabled. Standalone evaluation and recording warn on compatible
task changes. Tests check that input changes and UPDeT task changes still fail,
and that equivalent PettingZoo options compare equal across API and CLI forms.
RWARE v2 checks cover same-width changes from cell positions to normalized
coordinates in vectors and dictionaries. Both image formats omit these
positions, so the coordinate switch has no effect on their checkpoints.

Replay v6 requires the last completed periodic evaluation step and the private
policy and collector streams for each active pass. It also checks the training
random state, including policy sampling for uniform and prioritized replay,
cached Gaussian draws, and the per-worker generators used at reset.
Model-only loads and standalone evaluation leave replay and its streams alone.

Full replay also carries the pending training returns, lengths and environment
totals and the last runner, learner and summary steps. The selected checkpoint
starts the next save interval. `test_checkpoint_evaluation` compares the scalar
histories and save steps of uninterrupted and restarted QMIX runs for both
collectors. It covers warm-up, unfinished reports and simultaneous summaries
and saves. Elapsed time is measured per invocation. Separate checks cover HAPPO
agent IDs, EMC curiosity and invalid reporting state before W&B resumes.
`test_logger_utils` compares rendered console tables across consecutive resumes,
including sparse metrics and missing values. Previous display values never enter
the new run's local scalar history, Sacred, TensorBoard or W&B.

`test_optimizers` checks the preset defaults and performs a real update with the
other optimizer on each learner. It also checks independently selected auxiliary
optimizers and the two COMA rates. Switching families on resume must fail even
before the first update. Standalone COMA evaluation, replay and video capture
can load Adam-trained policies under the RMSprop defaults.

Optimizer checks cover FP32 underflow and overflow, zero-gradient coordinates,
and the separate ICES learner and baseline epsilons. RMSprop tests check the
squared-gradient average at zero decay and near one. Adam ignores `optim_alpha`,
including when an auxiliary model uses RMSprop. Both search commands reject
an invalid epsilon or active RMSprop decay anywhere in the grid before launch.

The clipping tests exercise both values of `use_grad_norm_clip` on every learner.
They check live parameter updates, pre-clipping norms and rejection of invalid
active limits at startup, in direct construction and in both grid commands.
The auxiliary tests cover CDS vector and pixel predictors, CommFormer's separate
edge switch, and ICES baseline and Pyro settings across checkpoint restores.

The algorithm matrix restores trained optimizers with changed settings and checks
each parameter group against the new run while matching moments and step counters
to the saved run. `test_checkpoint_regressions` compares the next QMIX update and
resave with uninterrupted Adam after a deliberate learning rate change. It also
checks distinct groups and override logs. `test_exploration_components` covers the
EOI and MAVEN optimizers. `test_ices_explorer` checks ICES's original per-horizon
decay and the optional environment-step schedule. It verifies both logged rates
through an in-memory W&B transport, warm-up, repeated updates at one step, short
budgets, and unequal global and local optimizer histories. With a decay factor of
one, both variational priors must learn at the configured constant rate. Configuration
and grid tests reject invalid factors, horizons and update counts before training
while preserving zero world-training steps. Checkpoint tests cover changed
budgets, incomplete schedule metadata and immediate resaves before Pyro consumes
the restored moments. Increasing the logging interval during warm-up must retain
each world model's first report and its own subsequent reporting steps.

The evaluation tests in `test_replay_storage` check compact frames, frozen features,
object boxes and worker counts against the configured, host and simulated CUDA
limits. Trajectory tests check the shared host allowance for sequential exports,
FP32 pixels with restored borders, flattened feature states and unequal episode
lengths. An interrupted state write must preserve the previous archive and remove
staging files. `test_checkpoint_evaluation` verifies that the runner closes its workers
when the rollout exceeds the budget for evaluation, trajectory export or video
recording. Each mode rejects the rollout before model loading. Incompatible
inputs stop model-only and replay resumes, evaluation and recording before
collection. The same module loads trained
QMIX checkpoints through production orchestration and collects complete episodes
with the episode and parallel runners.
Four parallel environments with an eight-episode budget must collect two batches,
emit one evaluation summary at the checkpoint step, and leave the loaded weights
and training step counter unchanged. Replay-only evaluation requests replay saving
once; runners release their environments and owned workers/pipes before returning.
The existing normalization is preserved: counts below one batch become one batch,
and larger nonmultiples round down. These checks use the CPU runner fixtures and
run in every Python/NumPy core job through `tests.run_core_tests`.

`test_checkpoint_normalization` checks all 24 presets using running reward/return moments,
including EMC's auxiliary learner. Enabled normalization requires `reward_normalization.th`
and/or `return_normalization.th`, containing the mean, population variance and sample count.
EMC saves independent auxiliary reward moments under `curiosity/`; that directory is required.
Missing files, malformed values and incompatible feature dimensions fail loading. There is
no fallback to fresh statistics. Disabled normalization needs no normalization files.
Tests cover 66 enabled profiles, exact state round trips, saved precision, destination-device
transfer, detached independent tensors and subsequent real optimizer updates/PER priorities.
The comparisons match existing target synchronization, including CDS predictors. They do
not establish complete training-state reproducibility. These tests run in every Python
3.8-3.14 core compatibility job through `tests.run_core_tests`.

`test_popart_checkpoint` checks `value_normalization` for HAPPO, MAT-Dec and CommFormer.
With a zero learning rate and known returns, it verifies the critic loss and decoded
value for `none`, `valuenorm`, `popart` and HAPPO's `valuenorm_per_minibatch`.
The tests shift the return distribution to distinguish HAPPO's two ValueNorm schedules.
The default updates once per value-loss branch. The alternative shares one target.
The tests count updates across epochs, exclude padding and check that PopArt preserves
predictions in reward units when it rescales the value head.

All normalized modes require `value_normalizer.th` (one per HAPPO agent). Vector and
image checkpoints restore all three running statistics, decoded predictions, returns,
losses and the next optimizer update. Missing or incomplete statistics fail loading.
The `none` mode saves and restores without this file. Tests also cover input gradients,
float32/float64 conversions, meta-device buffers and CUDA when available. They run in
the Python 3.8-3.14 core compatibility matrix.

`test_data_components` checks that `soft_policies` masks illegal actions before
sampling or selecting the most probable action. HAPPO returns the selected action's
log probability under the masked policy in both cases. `test_policy_consistency`
checks greedy evaluation for shared and non-shared COMA, IA2C, MAA2C, IPPO and
MAPPO, plus HAPPO and EOI with MAA2C. Set `test_greedy=False` to reproduce the
previous sampling rule during evaluation. Training still samples in both modes.
Greedy evaluation consumes no action draws, which can change later seeded rollouts
when training and evaluation share a random stream.

For MAGIC, `test_policy_consistency` traces gradients from the action and value
heads across the LSTM detachment boundary. It checks full-episode gradients
with `detach_gap=0` and the released experiments' ten-step interval. It inspects
both processors' adjacency matrices for independent, shared and complete graphs.
The default scheduler encoder averages eight 32-feature heads. A controlled
projection checks the mean and each head's gradient. Resume checks distinguish
encoder widths and head counts even when the projection matrix size is unchanged.
The tests compare live rollout outputs with reconstruction from saved Gumbel draws,
including partial replay recovery, optimizer updates and graph-mode compatibility
on resume. Complete graphs use no scheduler parameters or random graph draws.
For independent graphs, a controlled change to the first adjacency tests whether
the second decision depends on the first round's messages. Tests also trace
the corresponding gradient and reject incompatible settings at equal widths.
The four message encoder and decoder combinations are checked against the
two-round calculation, including scheduler inputs and gradients. Restoring a
decoder-only run requires both projection settings, even when another layout
has the same number of parameters.

`test_algorithm_configs` checks that policy presets require `soft_policies` and
that both COMA variants validate their exploration settings before collection.
It exercises all 40 supported learner and critic pairings across 11 presets.
A2C and PPO require one value per agent. COMA requires one value per action
for each agent. Startup and direct construction reject incompatible or unknown
critics. Both grid commands check later combinations before launching any run.
EOI uses the A2C check only when its MAA2C learner is active.
The observation switches for agent IDs, previous actions and appended local
observations require booleans. Tests cover every preset's declared fields,
both grid launch modes and direct policy construction for the shared input builder.

The epsilon-greedy checks cover decreasing, constant and disabled exploration,
the independent evaluation probability and invalid durations. Startup, direct
selector construction and both grid commands reject invalid active settings.
EOI uses these checks only with its QMIX learner.

ICES also checks its intrinsic action probabilities at startup, in both grid
commands and during direct controller construction. A floor above the start
must fail even when the start is zero. With epsilon exploration disabled, fixed
action heads verify which policy acts at constant probabilities of zero and one
and that evaluation always uses the extrinsic policy.

`test_policy_consistency` checks the paper's episode schedule, PyMARL's environment-step
schedule, custom endpoints and durations, constant and zero mixing, legal action masks
and unmixed evaluation. It recomputes the counterfactual baseline, actor loss and
gradients after reordering episodes with different exploration weights.
`test_checkpoint_evaluation` changes the schedule on resume and checks that restored
episodes retain their original weights while new episodes use the resumed clock.

`test_ppo_advantages` checks GAE against hand-calculated targets for true terminals
and time limits. It checks all eight combinations of estimator, update frequency
and advantage normalization with shared and non-shared MAPPO/IPPO. The actor and
critic both train every epoch, even when the rollout estimates stay fixed.
The same tests check the pre-update value reference across epochs and rollouts,
elementwise clipping, masked gradients and both squared and Huber losses.

`test_ppo_checkpoint` checks IPPO/MAPPO with shared and non-shared policies. Production loading
restores `old_mac` from `targets.th`, including when the reference differs from the
actor. After a normal update, tests load into fresh and previously trained learners, require unit
probability ratios before optimization, and verify independent storage and no old-policy
gradients. First resumed calls with one or four PPO epochs match continuing policy/critic
losses, weights and optimizer moments, with normalization enabled or disabled. The reference
stays fixed throughout those epochs and refreshes only after the complete update. Target
critics, batches and RNG are matched to isolate this behavior; no test-side reference-policy
synchronization is used. These tests run in every Python 3.8-3.14 core compatibility job.

`test_nstep_returns` checks true termination, time-limit bootstrapping with both
`add_value_last_step` settings, unequal episode lengths, nonfinite padding, zero
and finite horizons, agent broadcasting, dtype/device preservation, and gradients.
It also trains real online critics through all eleven A2C/PPO/COMA configurations
using known target predictions and the explicit EPyMARL settings for PPO and COMA.
For both COMA variants, it compares TD(lambda) against a finite mixture of n-step
returns and verifies that the default critic update uses lambda 0.8.
Final observation-only slots are excluded from
transition losses and reward/return moments; padded and unpadded episodes must
produce the same targets, moments, and critic updates. These tests run in every
core Python/NumPy compatibility job through `tests.run_core_tests`.

`test_coma_critic` verifies the paper, PyMARL and EPyMARL critic updates for both
COMA presets. It checks actor inputs, valid timestep order, target copies inside
and after a sweep, and the separate optimizer and batch counts across a restart.

`test_truncation_masks` collects unequal two- and four-step episodes through the real
parallel runner. It checks exact IQL losses and PER priorities with zero Q-values,
terminal/truncated mixtures, nonzero bootstrap values, ordinary/double Q-learning,
and unequal importance weights. Padded versus trimmed episodes must retain the same
transition losses, finite gradients, optimizer updates, and priorities across all
14 affected algorithm configurations (including registered QTRAN). Short episodes
have out-of-range action placeholders at the final observation and in padding.
Separate checks compare all optimizer histories for EMC curiosity and ICES Q-lambda
with and without those placeholders, including the full-length episode endpoint.
The focused comparisons isolate transition losses from normalization and CDS auxiliary
objectives. ICES retains its default multi-step TD-lambda return settings,
MAVEN its discriminator coefficient, and MASER its shaping/auxiliary coefficients.
Normalization and auxiliary invariance have dedicated regressions below and in
`test_auxiliary_masks`. The transition tests run in every Python 3.8-3.14 core
compatibility job through `tests.run_core_tests`.

`test_maven_discriminator` keeps the default mutual-information objective enabled
and verifies that each episode's last valid transition supplies its discriminator
input. Changing padding or trimming it must preserve inputs, logits, losses, gradients,
optimizer parameters/state and PER priorities. Coverage includes real parallel rollouts,
one-step and unequal-length episodes, mixed terminal/truncated endings, ordinary/double
Q-learning, unequal PER weights, batch companions and trainable raw-image encoders.
Final observations affect truncated bootstrap targets without extending the discriminator
trajectory; true-terminal targets do not bootstrap. Padding receives no discriminator
gradient. These tests run in every Python 3.8-3.14 core compatibility job.

`test_maser_auxiliary` checks subgoal selection and total losses against an oracle
that uses each episode's real transition prefix. Changed or removed padding
must preserve subgoals, losses, gradients, optimizer parameters/state and PER priorities,
with all MASER coefficients enabled. Coverage includes real parallel rollouts, QMIX/VDN,
one-step and unequal-length episodes, mixed endings, unequal replay weights, raw-image
distance encoders and rejection of empty episodes before optimization. Final observations
stay outside subgoal selection, exploration and distance regression.

The three MASER loss coefficients multiply individual TD, exploration and distance
directly. Configuration tests cover the published defaults, the 8m overrides, the
previous effective weights and zero coefficients. Both entry points reject the
retired `maser_auxiliary_loss_coef` and invalid weights or aggregation modes.

With `maser_loss_aggregation=original` (default), TD losses average over the batch's
valid transitions. KL averages over each agent's valid suffix. Auxiliary losses then
average across episodes and agents. With `maser_loss_aggregation=paper`, each TD
term averages over valid steps within its episode. Equation 10 sums the eligible KL
terms, local objectives across agents and losses across episodes. Distance regression
uses the valid-step mean in both modes. Tests vary the number of agents, episode
lengths and importance weights and compare priorities across both reductions.

MASER tests force the online and target networks to rank actions differently. With
`double_q=True` (default) the online network selects the action. With `double_q=False`
the target network selects it. Both use the target network for evaluation. Negative
legal values and reversed action masks check that both selectors pick the expected
subgoals and that exploration still uses the live policy from each selected goal.

The TD gradient test crosses both selectors, reward rules and reductions. The default
`maser_reward_allocation=original` uses each agent's selected next-step value even
at true termination. With `maser_reward_allocation=paper`, Eq. 4 uses the largest
legal online Q-value at the current step. The test checks team and individual
bootstraps at time limits and their suppression at true termination.

`test_maser_exploration` checks both reductions' direct Q-gradients against an independent
entropy derivative, including unavailable actions, inclusive subgoal suffixes, unequal
PER weights, final observations and padding. Isolated real optimizer steps must lower
policy KL with nonzero vector/CNN gradients and no exploration gradients in target,
mixer or distance networks. Real parallel terminal/truncated updates must change when
only exploration strength changes. Single available actions give exactly zero KL and
gradients; extreme finite utilities remain finite. Both MASER regression modules run
in every Python 3.8-3.14 core compatibility job.

`test_ices_returns` checks both TD-lambda and Q-lambda against independent forward-view
mixtures, including the reported `[11.8, 11.0]` targets with and without padding.
Mixed episode lengths/endings, lambda and discount boundaries, nonfinite padding,
empty storage, value-channel broadcasting, dtype/device, and exact gradients are covered.
Q-lambda retains its expected-minus-selected value correction on real rewards.
Real parallel ICES collections verify exact TD losses and PER priorities, detached
targets, and padding-independent updates of the extrinsic, intrinsic-policy, and
intrinsic-critic optimizers. The tests run in every Python 3.8-3.14 core job.

`test_normalization_masks` checks reward-only, return-only and combined normalization
across all 12 affected Q-learning, QPLEX/CDS, MADDPG and MAGIC presets. Two successive
updates of padded and trimmed terminal/truncated episodes must retain identical moments,
losses, parameters and PER priorities. Mixed real rollouts include genuine zero rewards,
terminal rewards and nonfinite reward padding. Empty updates preserve the running state.
MADDPG retains pooled scalar-agent reward samples and separate per-agent return features;
mixed Q-learning uses one joint return feature. MAGIC zeroes invalid rewards before
return accumulation. Its eight normalization combinations are checked against
discounted targets, actor and critic losses, and valid sample counts. The
default uses raw advantages. Optional advantage scaling uses the current batch
only, with separate tests for a singleton and identical residuals.
MADDPG trains its real actors and critics on IQL behavior batches;
its controller's separate parallel-runner selection issue is outside these checks.
CDS comparisons isolate normalization from its local-Q and attention regularizers,
which are covered by `test_auxiliary_masks`. These tests run in every Python 3.8-3.14
core compatibility job.

`test_emc_memory` sends complete parallel collections through the production memory
update block. It checks independent returns for every row, unequal episode lengths,
padding and final observation slots, true termination versus time limits, repeated
states before and after the scheduled index refresh, LRU eviction and fixed
raw-image projections. Real EMC updates verify memory targets,
gradients, parameter changes, PER alignment, and padding-independent reward moments.
The cache retains observed reward-to-cutoff sums at time limits; it does not invent
a zero future value for the final observation or substitute learned bootstrap returns.
These tests also run in every core Python/NumPy compatibility job.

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
- **Environment API / Python 3.8-3.14** uses `test.yml` for Python 3.8 and
  `test_3.9.yml` through `test_3.14.yml` for the other versions. Each is a thin caller
  of `test_environment_api.yml`, sharing package installation, CPU PyTorch, Xvfb,
  Atari ROM setup, dependency checks and uploaded logs. The broader compatibility
  matrix below also exercises NumPy profiles, installation, training and rendering.

The individual `test_algo_*.yml` workflows call `test_training_framework.yml` for
shared simulator setup. Each algorithm still runs in a separate Python process;
existing algorithm order, environment filters, and headless settings are retained.
The shared training workflow and the training-to-plot workflow install the package
with CPU PyTorch, verify dependencies and provide Xvfb for real simulator displays.
The focused ICES job installs the core test manifest, and plotting/ICES path filters
include their shared test helpers so fixture changes cannot bypass their jobs.

## Python, NumPy, rendering, and pixel compatibility

`test_python_compatibility.yml` runs 35 independent jobs with fail-fast disabled:

| Job family | Matrix | Checks |
| --- | --- | --- |
| Core | Python 3.8-3.14, plus Python 3.12 with NumPy 2 | Compile all modules; complete algorithm/component suite; Sacred experiments and short QMIX training; metrics, rendering and plotting-test independence; branch coverage |
| Windows configuration and search | Python 3.8 and 3.14 | Native paths, packaging and UTF-8 defaults, launcher arguments and process-tree cleanup |
| Windows runtime | Python 3.8 and 3.14 | Sacred output capture, real worker failures and rollouts, two-phase plotting grid and plotting isolation |
| Pixels/Waterworld/OpenGL | Same eight combinations | Exact Atari RGB values, saturated frame combination, partial observations, raw image preprocessing, NumPy/PyTorch conversions, actual OpenGL/SDL pixels, native-window cleanup and interpreter shutdown, Waterworld reset/steps and RGB/human rendering |
| Frozen encoders | Same eight combinations | Contiguous/strided embedding regression; real ResNet18, SlimSAM and CLIP weights; feature values/order, minibatching, unchanged pixels and gradient-free inference |
| Environments | Python 3.8-3.14 | Clean wheel installation and dependency metadata, `pip check`, installed Sacred experiment, Atari ROMs, all existing environment API cases, real Atari palettes, exact Overcooked/PettingZoo display pixels, all pretrained encoders, all existing training cases, and training-to-plot integration |

Python 3.15 is explicitly excluded. The matrix is an experiment until every
required job passes; a dependency/build failure is not reported as an environment
success. Every simulator case is retained, including the classic games, MPE,
Waterworld, raw pixels, and encoded observations. Tests use the actual backends and
ROMs; missing assets or unavailable rendering are failures in the integration jobs.
Training explicitly iterates over all 30 configurations in `tests.helpers.environment_configs.algorithms`,
with a fresh Python process and a separate log for each algorithm. The training
module's default QMIX filter is never used to stand in for the complete matrix.
`tests.images.test_frozen_image_encoders` additionally loads the real ResNet18, SlimSAM,
and CLIP weights to check finite float32 features, minibatch consistency, agent
ordering, and preservation of the input pixels. These checks require public model
downloads; their weights are not replaced with test doubles.

`tests.images.test_image_encoder_layouts` runs in the core suite and encoder jobs.
It checks trainable CNN settings before allocation and verifies that a one-feature
projection preserves pixel differences and gradients. Grid preflight rejects
empty projections and negative frame limits when the trainable CNN is selected.
Controlled tensors reproduce the former SlimSAM `.view()` failure for transposed,
channels-last, and sliced embeddings. Exact NumPy references verify that `.reshape()`
preserves feature values and agent order for singleton and larger batches, including
local environment encoding and centralized parent-runner encoding. The real SlimSAM
test separately compares delivered vectors with the model's actual embeddings in
logical channel/row/column order. It retains the existing checks for all three models.
The eight dedicated encoder jobs finish independently of long simulator training and
upload logs, resolved versions and `image-encoders.json` with shape/stride evidence.
The full-package jobs still rerun the model tests alongside simulator dependencies.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tests/requirements-encoders.txt "numpy<2"
python -m unittest tests.images.test_image_encoder_layouts tests.images.test_frozen_image_encoders -v
```

Select the NumPy constraint for the interpreter as described above; Python 3.13/3.14
require `"numpy>=2.3.3,<2.4"` for these checks.

`tests.plotting.test_plot_integration_isolation` runs the actual plotting integration test
methods in default order, reversed order and benchmark-only mode. It uses explicit
deterministic Sacred-format input fixtures and real plotting functions, checks that
shared inputs remain byte-for-byte unchanged, and rejects missing tasks, algorithms,
repetitions and failed runs. Deliberately disabled plotting calls must fail even when
stale plots or newly generated aggregate directories already exist. These fast checks
run in all eight core compatibility jobs and save `order-verification.json` plus plots.

`tests.plotting.test_plots_utils` runs all 12 real experiments in shared class setup.
The two phases share one hour and retain both PettingZoo environments, the same
training budgets and seeds 0, 1 and 2. QPLEX runs up to three independent experiments
at a time. MAA2C runs one at a time because each experiment starts ten environment
workers. The isolated launcher saves a YAML file and a log per algorithm.
The fast isolation suite exercises both phases with real launcher subprocesses and
checks the complete argument grid against the original fixture. Duplicate seeds fail
validation even when all twelve result directories exist.

Each test owns fresh outputs. The benchmark explicitly generates its own per-environment
JSON aggregates, uses each algorithm's evaluation timeline and maps constant task scores to
zero before averaging. The plots and CSV always show evaluation scores. Enabling
`plot_train` adds training scores to both. The CSV keeps timing rows in either mode.
All expected PNGs are decoded and checked, and aggregate metadata must include
every algorithm and repetition. The default
unittest loader is used without a custom order. Training-to-plot integration runs
before the long algorithm loop and uploads separate `plots-python-*` artifacts.
Temporary files are cleaned up after archiving when CI is enabled.

```bash
python -m unittest tests.plotting.test_plot_integration_isolation -v
xvfb-run -a python -m unittest tests.plotting.test_plots_utils -v
```

To reuse a complete existing Sacred input tree explicitly, set `PYMARL_PLOT_INPUTS`
to its `sacred` directory. This bypasses training only; all completeness checks and
fresh plotting still run. The standalone benchmark is selected with
`python -m unittest tests.plotting.test_plots_utils.TestPlotUtilsIntegration.test_benchmark_average_plot -v`.

`python -m unittest tests.runtime.test_sacred_compatibility -v` checks the temporary
`pkgutil.find_loader` bridge against loader identity, missing modules, namespace
specs, cached modules without specs, and exception chaining. Fresh subprocesses
exercise both the interpreter's native API state and a deliberately removed
attribute, so older Python jobs also exercise the fallback. The real public entry
point runs plain QMIX and EOI with the same deterministic two-agent fixture. The
API selects QMIX with reward shaping. The CLI exercises default QMIX exploration
and explicit auxiliary gradients. All runs check the original task returns.
Both IVF modes save online and delayed networks and the intrinsic optimizer.

The CLI also trains IQL with just `mixer=qmix` and VDN_ns with explicit QMIX
widths and depth. The algorithm tests check that all four IQL and VDN presets
update the mixer while retaining their original target schedules. Grid tests
cover both hypernetwork depths and reject invalid dimensions before launch.

Two CLI runs select QPLEX with `mixer=qplex_qatten` and check finite losses for
two updates each. One uses the preset's `state` attention keys and one overrides
`attention_key_mode=selected_q`. A controlled joint-action comparison shows how
selected utilities in the keys can reverse the greedy ordering. Checkpoint tests
verify that both key layouts round-trip and that switching between them fails.
For QPLEX, CDS and EMC the tests check mixer widths, head counts and advantage
depths at startup, in both grid commands and during direct construction. The
simple advantage network supports one or two layers. Attention adds the
three-layer option. Neither one-layer network needs a hidden width.

Sacred uses its native capture mode (Python streams on Windows, file descriptors
on POSIX). The short independent experiment waits for Sacred to capture both
streams before returning. Assertions check the saved output, finite metrics,
changed checkpoint weights and environment closure. This focused test does not replace the real
simulator training jobs. The core compatibility artifacts retain both subprocesses'
logs, configurations, metrics, checkpoints and verification reports under `sacred/`.

`tests.images.test_pettingzoo_pixels` checks every output pixel for deterministic
frames, including values above 127 and sums that must saturate at 255 instead of
wrapping. `tests.rendering.test_pettingzoo_rendering` verifies palette presence in real Atari
frames and actual reset/step images through the production wrapper. Palette presence
alone does not establish player identity: matching colors also appear in the HUD.
`tests.rendering.test_rendering_pixels`
checks RGB ordering, vertical orientation, buffer ownership, and window closure.
It also renders SimpleCrypto's four-channel message colors as RGB while preserving
the complete communication state; message channels must not become display alpha.
`tests.rendering.test_rendering_cleanup` checks Capture Target and Box Pushing through their
real public wrappers, plus both geometry and image viewers. It requires native
window deregistration and released OpenGL contexts after closure, supports repeated
close calls and partial initialization, preserves backend errors for explicit retry,
and compares exact RGB frames before closing and after reopening the same state.
User-close handlers must stop rendering once the context has been destroyed.

Fresh subprocesses render six real windows each and exercise explicit cleanup,
interruption cleanup and actual interpreter shutdown with abandoned viewers.
Assertions inspect complete stderr, not only exit codes: ignored destructor errors
fail even when Python exits successfully. A deliberately broken finalizer verifies
that this diagnostic check works. Its expected traceback is retained separately in
`renderer-cleanup/broken.stderr.log`; it is not a production cleanup failure.
The eight Pixels/Waterworld/OpenGL configurations run these checks, and the full
simulator jobs repeat them with the complete dependency stack. Artifacts retain
before/after PNGs, subprocess stdout/stderr and `renderer-cleanup/verification.json`.

The full environment API suite additionally sets `PYMARL_REQUIRE_RENDERING=1` so
wrappers that catch a display error and disable rendering cause a test failure.

`tests.rendering.test_frame_viewer` reads actual SDL renderer pixels for asymmetric RGB frames,
including negative strides and resized images. It verifies input ownership, separate
windows, unrelated events and display surfaces, partial initialization, user closure,
and explicit/interrupted/normal-exit cleanup in subprocesses. No global Pygame quit
is allowed to close unrelated windows. The real Overcooked and PettingZoo integration
tests compare native frames against the displayed pixels and verify that rendering
does not modify policy observations. These checks use `opencv-python-headless`.

Run the focused checks after installing the appropriate dependencies:

```bash
python -m unittest tests.images.test_pettingzoo_pixels -v
xvfb-run -a python -m unittest tests.rendering.test_rendering_pixels tests.rendering.test_rendering_cleanup -v
xvfb-run -a python -m unittest tests.rendering.test_frame_viewer -v
xvfb-run -a python -m unittest tests.rendering.test_overcooked_rendering tests.rendering.test_pettingzoo_rendering -v
PYMARL_REQUIRE_RENDERING=1 xvfb-run -a python -m unittest tests.environments.test_envs_api -v
```

The last two commands require the complete environment dependencies, installed
Atari ROMs, and an X display supplied by Xvfb. OpenCV stays headless; Pygame displays
the RGB-array frames. Package dependencies no longer vary with `DISPLAY`.

Each full environment job builds wheels with `DISPLAY` unset and under Xvfb, then
installs the former into a fresh virtual environment. Current build tools and CPU
PyTorch wheels are installed first; no Setuptools or NumPy compatibility pins are
pre-applied. The package's own requirements must select the supported runtime stack.
`tests/helpers/installation_smoke.py` runs from outside the checkout, verifies the imported
package origin, identical wheel/installed dependency metadata, `setuptools<81`, and
exactly one headless OpenCV distribution. It also executes a real Sacred experiment
and checks its result and persisted scalar metric. `pip check` validates the resolved
dependency graph. The `installation-python-*` artifacts publish this evidence and
the focused SDL/Overcooked/PettingZoo display results before the long API/training jobs.

Artifacts include exact dependency versions and real PNG frames for visual review.
The `environments-smoke-python-*` artifacts appear before the longer training matrix
finishes, so installation, API, palette, display, and encoder failures can be reviewed
early. The final artifacts additionally contain one training log per algorithm.
Shell pipelines use `pipefail`; writing logs through `tee` cannot hide a failure.

`tests.images.test_atari_observations` independently establishes controller identity by
replaying the same seed with one player's movement changed at a time. Its oracle
excludes scores and the Space Invaders lives numeral, so a HUD pixel cannot pass
as a visible character. The measured assignments are:

| Game | Object/controller | RGB |
| --- | --- | --- |
| Entombed Cooperative | `first_0`, purple player | `(197, 124, 238)` |
| Entombed Cooperative | `second_0`, yellow player | `(232, 232, 74)` |
| Space Invaders | `first_0`, green cannon | `(50, 132, 50)` |
| Space Invaders | `second_0`, gold cannon | `(162, 134, 56)` |
| Space Invaders | Orange moving shields | `(181, 83, 40)` |
| Space Invaders | Magenta flying saucer | `(151, 25, 122)` |

The Space Invaders firing test replays the same start with both the six-action and
18-action sets. For each player and direction, it compares idle, movement alone
and movement with FIRE. The cannon must move the same distance in both moving
trials. The combined command must also launch a projectile from the moved cannon,
visible at successively higher positions in three raw frames. The backend fixture
checks the exact two commands for every action and covers an episode ending after
the movement frame.

Paired full/partial wrappers then receive identical actions. Assertions check that
partial views retain the acting player's pixels, remove the teammate's palette,
and preserve all other pixels. Full views must use the latest visible player mask
from the two source frames. If the ROM draws no character in either source frame,
the test requires its absence instead of inventing a position. Separate movement
and visibility requirements prevent that condition from making the test vacuous.
The moving-shield check also rejects stale shield positions after frame combination.
The saucer audit derives its color from the real sprite at the independently decoded
ROM position, then requires its mask to match the newer frame in both agents' full
and partial views for every encountered moving pair. Vacated sprite positions must
also match the newer frame, even when another object occupies those pixels. Exact
synthetic cases additionally cover stationary saucers, appearance, disappearance,
and projectile overlaps. Current saucer pixels remain visible to both agents.

Partial observation masks apply only within each game's playfield. Top and bottom
HUD bands remain identical to the full observation. Space Invaders temporarily draws
its shared lives numeral in the cannon row; reset and step read the ROM's display
flag at RAM[120] to protect that rectangle only while the numeral is visible. This
flag selects which existing image pixels to retain; it is not exposed as an extra
policy input. A permanent unmasked rectangle would reveal a cannon passing through
it, so the real-game test also drives the gold cannon across this position and
requires it to stay hidden in the green player's view.

Earlier whole-image masking removed 18 top-HUD pixels per Entombed view and 192 per
Space Invaders view in these trajectories, as well as gold lives/status pixels.
The regression now requires zero modified HUD pixels at reset and during play.
These controlled rollouts validate the configured ROM layouts, not every possible
game state or an arbitrary alternate ROM/palette.

The `Atari observation semantics` workflow runs this audit on Python 3.8-3.14 and an
extra Python 3.12/NumPy 2 configuration. Install `tests/requirements-atari.txt`, CPU
PyTorch/torchvision, and the Atari ROMs, then run:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
  python -m unittest tests.images.test_atari_observations -v
```

Its artifacts contain controller measurements, source frames, combined full views,
masked per-agent views, and the actual resized CHW observations saved as RGB PNGs.
The older rendering smoke artifacts come from the original environment's renderer;
those screenshots do not show the partial-observation mask. SDL dummy mode validates
RGB observations here; the separate Xvfb jobs validate display rendering.

`tests.environments.test_waterworld_compatibility` exercises the unchanged PettingZoo 1.24.3
backend through the production environment factory. Two seeds must reset with
finite two-component velocities for evaders and poison objects, advance their
positions during real physics steps, and produce finite agent observations and
rewards. It checks actual RGB frames and a human-mode window under Xvfb, including
window cleanup. This catches the NumPy 2.4 array-to-scalar failure during reset;
the test does not replace the simulator or convert its velocities itself.
The focused checks run in the eight Pixels/Waterworld/OpenGL jobs and save a JSON
report plus PNG frames alongside the numerical-stack versions. To run them alone:

```bash
python -m pip install -r tests/requirements-waterworld.txt
xvfb-run -a python -m unittest tests.environments.test_waterworld_compatibility -v
```

`tests.helpers.import_helpers.isolated_project_imports` restores only the project namespace
when a fixture temporarily bypasses optional simulators. Native third-party
modules remain cached, avoiding NumPy 2 FFT reinitialization errors. A fresh-process
regression exercises this with a real scikit-learn KDTree and NumPy FFT import.

## Episode endings and bootstrap observations

`test_episode_endings` covers modern and legacy Gym flags, scalar/agent-vector
broadcasting, nested limits, and native-terminal precedence in the CPU suite.
`test_environment_endings` passes controlled transitions through all six production
wrapper families, including every intermediate Atari substep, final player masks,
HUD preservation, and the noncooperative PettingZoo dictionary interface.

The PettingZoo adapter counts a shared score once in Pistonball, Cooperative
Pong and Entombed Cooperative. Parallel backends still return one entry per
player. Tests compare Pong and Pistonball with their native rewards,
including teams of four and twenty pistons. For Entombed, each frame
contributes once even if a terminal or timeout interrupts the four-frame
move. Space Invaders still adds both players' scores, including equal
scores on the same step.

Only the three shared-score games gain the `team_score` marker in PettingZoo
model and replay metadata. Start fresh for these games. Earlier runs summed
the copies, multiplying the score by the number of players.

The five Gymnasium wrappers also receive tensor and NumPy actions shaped
`(agents,)` and `(agents, 1)`. The checks cover Overcooked player order, integer
indices, unchanged controller storage and rejection before a malformed action
reaches a backend. NumPy array-to-scalar deprecations fail this regression.
`test_gym_flattening` checks exact per-agent encodings against explicit examples for
Discrete (including nonzero starts), multidimensional MultiDiscrete, scalar/matrix
Boxes, MultiBinary and nested Dict/Tuple spaces. Both legacy and modern backend APIs
must produce float32 vectors matching the declared output spaces without mutating
native inputs or spaces. Production Gymma reset/step/reset checks cover heterogeneous
padding, centralized state, agent accessors, action dimensions and terminal/truncated
endings. The state width declared before reset must match the concatenated vectors
even when a backend advertises a different native state size.
Gymma action checks cover both signs of Discrete offsets, zero-based masks,
padded slots, invalid indices and ownership of the original controller actions.
Gymma leaves scalar rewards unchanged. Per-agent arrays must have the expected
width and agree with equivalent lists and tuples for both `sum` and `mean`.
Grid and Sacred tests check `env_args.reward_scalarisation` through startup.
For vector rewards, changing it blocks training and replay resume and warns
during standalone evaluation.
These scenarios run in every Python 3.8-3.14 pixel job, including NumPy 2,
and the full simulator jobs. Focused execution requires only NumPy and Gymnasium:

```bash
python -m unittest tests.environments.test_gym_flattening -v
```

`test_observation_accessors` checks all six wrappers after reset, step and repeated
reset. It verifies exact per-agent values, shapes, dtypes and cache ownership, with
reversed PettingZoo dictionary ordering, unequal vector sizes, raw CNN images,
frozen features and deferred centralized-encoder RGB frames. The eight Python/NumPy
pixel jobs run these checks and save `observation-accessors.log`. The real simulator
API suite also checks every agent accessor after reset and each step, including
final observations, alongside its existing rendering and state checks.
The same module checks PettingZoo option parsing at the backend factory and
verifies that both discrete and continuous action samples repeat after a seeded
reset and continue from the saved sampler state after checkpoint restoration.
Step tests follow NumPy and PyTorch actions into the backend, including singleton
and multidimensional Box shapes, integer team actions and invalid inputs.
PettingZoo state checks cover missing and reordered agents. Each absent vector,
image or embedding contributes a zero-filled slot in the central state, while
the public observation dictionary retains only the IDs the backend returned.
`test_real_environment_endings` also compares seeded Simple Spread, Simple Tag
and Simple World Comm rollouts with their native PettingZoo counterparts. It
checks discrete and continuous actions through truncation, including the default
food and forest counts, explicit overrides and invalid populations.

`test_runner_endings` uses real episode/parallel runners, spawned OS workers, replay
insertion/sampling, and a real QMIX update. A controlled target value distinguishes
reward-only terminal targets from bootstrapped truncation targets; final observations,
parameter updates, finite values, and worker cleanup are asserted independently.
These checks run in all eight Python/NumPy pixel-job configurations, alongside
the bundled warehouse inactivity/step-budget regressions.

The full environment jobs additionally run `test_real_environment_endings` with real
Box Pushing, Capture Target, LBF v2/v3, RWARE v1/v2, Pressure Plate, Overcooked, and
Atari ROMs. Gymma tests run the external releases to their native 50- and 500-step
limits. Both versions of each task preserve the bootstrap state at timeouts,
including RWARE inactivity. A real final food pickup remains terminal even at
the LBF limit. Overcooked's native task horizon retains terminal semantics.
The RWARE v2 checks deliver a requested shelf and verify its reward and replacement
on all four single-robot hard maps. Both RWARE versions also exercise two
simultaneous deliveries on tiny easy maps with 14–19 robots. The tests verify
queue capacity, distinct replacement requests, explicit sizes, larger maps
and preservation of external Gymnasium registration defaults.
Two simultaneous RWARE deliveries with seed 14 reproduce a repeated reward
for waiting in the original mode. The default must keep parked shelves out of
the replacement queue and its sensor flags. Both modes check the spare capacity
needed for explicit queue sizes and reject incompatible training resumes.
Each Gymnasium adapter must close its backend once if time-limit setup fails.
Fresh processes check both LBF import orders, preservation of native registrations
and the caller's warning policy. The 47 LBF v3 layouts are reset and checked for
board size, visibility, team, food count and levels. On a native and a custom
two-player layout, each solo pickup must fail and joint loading must succeed.
For LBF v3, repeated seeds reproduce a fresh board. Checkpoint restoration
also reproduces the next unseeded board when every previous player position
would otherwise obstruct the next spawn.
Joint movement tests cover both LBF versions. A contested cell, stationary
player, wall or loader blocks following players. Chains ending at an empty
cell, swaps and uncontested rotations must succeed. Loading still earns the
normal reward when followers are blocked.
LBF action mask tests compare the EPyMARL default with per-player native
availability at reset, after failed commands and after a joint pickup at
the time limit. They check legal sampling, unchanged action indices and
the last bootstrap mask. Model and replay restores reject mode changes.
Food placement tests compare exact mode with consecutive native draws,
including seeds that start with too few foods. They verify the accepted
observations, masks, reward denominator, time budget and generator state
for grids and vectors. Native placement warns once per environment. Exact
placement rejects impossible 5x5 requests and fails on retry exhaustion.
Model and replay checkpoints also reject placement changes during training.
Cooperative v3 loading tests use custom levels that permit a solo pickup
under the released rule. Joint mode counts loaders per target and still
requires enough combined strength. Tests check multiple foods, invalid
commands, penalties, player scores, masks and both endings at the cap.
Training and replay restores reject a change of loading rule.
Rectangular LBF vector tests compare each food and observer position with
the native board on 5x9 and 9x5 layouts, with and without player levels.
LBF visibility checks compare the two versions on identical boards, including
corners, edges, interior cells and the last transition. They cover player
vectors with and without levels, full visibility, unchanged food records,
compact padding and the centralized state. Grid tests compare all three native
layers and verify that a concurrent vector task retains its original registration.
Gymma also checks interruption during seeding, preservation of the first error
when cleanup fails, and ownership through a successful reset/step/reset cycle.
The native Overcooked observation checks cover both player orders, signed feature
vectors, the secondary player index and independent samples of the simulator state.
The simulator tests also verify JSON round trips across layouts with different recipes.
Legacy backends must provide `TimeLimit.truncated` to identify a timeout: an adapter
does not guess that an undocumented `done` flag is truncation from its timing alone.
The existing PyMARL `(reward, done, info)` interface is unchanged; `episode_limit`
in `info` identifies truncation-only endings for both runners' replay masks.

CI saves `episode-endings.log` and the numerical/cleanup reports under
`episode-endings/`. Compatibility run concurrency includes the commit SHA, allowing
a previous full run to finish while a subsequent correction is tested.

## MPE rewards and noise reproducibility

`test_simulator_dynamics` checks that Gymma registration imports neither spread
scenario. Every numbered SimpleSpread and DoubleSpread task constructs private
worlds on demand and reproduces the same observations for the same seed.
When the Gymma environment API overrides a numbered task's scenario,
the new scenario uses its own defaults or explicit team size.
`test_updet_entities` compares the resulting observation fields and visibility
rules with the corresponding registered task, including qualified MPE names.

UPDeT shares a landmark type by default in ClimbingSpread. The algorithm
option `climbing_spread_landmark_ids=True` assigns a learnable type to each
landmark slot independently of the occupancy rule. Tests swap the five- and
eleven-point goals, check action values and memory, and verify updates to
all three landmark embeddings. Old checkpoints keep the shared type. A
change in either direction fails before tensor loading, even for evaluation.
The flat observations in replay stay unchanged.

The standalone particle adapter can use an initialized world without callbacks.
Tests check empty float32 observations and restoration of the original layout
on reset. The noise stream continues unless explicitly reseeded. Empty reset
options are accepted. Unsupported options and Boolean action indices fail before
the world changes.

For MPE tasks with opposing roles, run and grid checks require
`allow_mpe_combined_reward=True` to train or resume with `sum` or `mean`.
Checkpoint evaluation and recording remain available without this flag.
`test_simulator_dynamics` checks the sum and mean against the native agent
rewards through the direct environment API on all six opposing-role tasks.

Five independent start filters reject a layout only when its built-in team
score is strictly positive before the first action. All default to false.
The tests compare the accepted positions and random stream with successive
unfiltered resets. Each retry draws the entire layout. After 64 unsuccessful
draws, reset raises an error. Keep these options fixed when resuming training.

| Gymma option under `env_args` | Score checked at reset |
| --- | --- |
| `mpe_double_spread_avoid_positive_start` | Occupancy count, including the unique-agent rule |
| `mpe_climbing_spread_avoid_positive_start` | Both payoffs with the selected radius and priority |
| `mpe_simple_adversary_avoid_positive_start` | Combined distance rewards |
| `mpe_simple_tag_avoid_positive_start` | Combined contact rewards and boundary penalties |
| `mpe_world_comm_avoid_positive_start` | Combined payoffs including the selected food term |

These checks use the same sign for both reductions. SimpleTag and SimpleWorldComm
can change on the first step even without movement commands because contacts
exert forces. The filters never simulate a step or suppress its reward.
The three opposing-role tasks still require consent for combined training.

`mpe:SparsePredatorPrey-v0` ends on the first step with at least two
predators in capture range. Seed 568 and four idle actions give native
rewards of `[1, 1, 0, -20]` and terminate all four agents. Tests check the
strict 0.225 cutoff, a capture on the final allowed step and a timeout
without capture. Only the timeout permits bootstrapping. SimpleTag and
standalone `make_env("sparse_predator_prey")` calls retain their original
behavior. An explicit `done_callback` still takes precedence.

With `env_args.mpe_sparse_predator_prey_avoid_initial_capture=True`, resets
reject an existing capture even when the prey's penalty makes the combined
reward negative. This switch is separate from the cooperative task's option.

`mpe:CooperativePredatorPrey-v0` keeps the same capture rule and assigns
the prey a deterministic escape policy. Seed 76257 and three idle actions
give two predators one point each and terminate the episode. From seed 0,
a twelve-step pursuit catches the moving prey while idle predators time out.
Tests cover both reward reductions, resets, evasion near the edge and
the prey's position and velocity in all three predators' observations.
UPDeT includes those four fields in one prey token per predator. The QMIX
and UPDeT training checks use seed 76257 without `allow_mpe_combined_reward`.

The independent `env_args.mpe_predator_prey_avoid_initial_capture` option
defaults to false. When enabled, it redraws the entire layout from the same
random stream if two or more predators already satisfy the capture rule.
Tests check that valid starts consume no extra draws, including a single
predator in range. Seed 15743 requires two redraws. With seed 1571, idle
predators earn nothing but a move into range still wins on the first step.
Old checkpoints and replay files use the default. Changing this option
requires a new training run.

The top-level `mpe_predator_prey_progress` switch defaults to false. The
learner tests check the bounded progress reward for the second-closest
predator under both reductions. They exercise changes in predator order,
true terminals, timeouts, padding, normalization and real QMIX and
UPDeT updates. Replay retains sparse rewards. Resuming a shaped run requires
the same switch and discount, while standalone evaluation always scores
captures alone.

Gymma uses the team total once for SimpleSpread, ClimbingSpread and
SimpleReference in both `sum` and `mean`. Standalone MPE still sends a copy
of that total to each agent. Tests compare both modes with standalone MPE
for every registered SimpleSpread size under identical seeds and actions.
SimpleReference tests start with partner payoffs of -1 and -0.25, check the
team score of -1.25, then move and exchange messages. Custom reward callbacks
retain the native vector reduction.

SimpleSpread counts self-collisions by default. With
`env_args.mpe_spread_exclude_self_collisions=True`, two distinct agents
at the same position still collide and benchmark counts follow the reward.
With `env_args.mpe_world_comm_food_proximity=True`, SimpleWorldComm subtracts
0.05 times the distance to the nearest food from the prey reward. The default
adds it. Tests isolate the distance term from capture, food and boundary events.

Gymma counts each MultiSpeakerListener pair once, using its speaker's reward.
With scores of +10, -1, -1 and -1, `sum` gives 7 and `mean` gives 1.75.
Tests check reassigned partners, equal scores across pairs and scenario overrides.
Standalone MPE and benchmark data still expose all eight rewards. Custom callbacks
retain per-agent reduction. Model and replay checkpoints record the pair reduction
so training cannot mix the old doubled sum with current rewards.

MultiSpeakerListener keeps the original bonus cutoff near 0.4153 by default.
With `env_args.mpe_multi_speaker_listener_linear_cutoff=True`, the +10 bonus
applies strictly below 1.5 times the combined radii (0.1725 with the bundled
sizes). Tests check both members across changes in listener position.
MultiSpeakerListener computes the current pair's score on each call, even
when a caller replaces or disables the post-step hook. Tests interleave
two worlds and move a target between reward queries. The `pair_rewards`
diagnostic reads current scores from the last world scored.

MultiSpeakerListener accepts every starting layout by default. With
`env_args.mpe_multi_speaker_listener_avoid_initial_bonus=True`, it redraws
all pairings, targets and positions until no listener starts inside its
assigned bonus radius. The selected cutoff applies on reset and on every
step. Seed 3 skips three draws at the original radius and accepts the first
draw at the linear radius. Tests compare both random streams with successive
unfiltered draws, allow a bonus on the first move and check that 64 invalid
draws raise an error. Start a new training run when changing this setting.

ClimbingSpread counts an agent on a landmark below twice the larger radius
(0.30 by default). With `env_args.mpe_climbing_spread_require_overlap=True`,
the distance must be strictly below the sum of both radii (0.20). Tests
check joint and lone-agent payoffs, both boundaries, changes to landmark
size and the priority of overlapping goals.

By default, each ClimbingSpread agent scores its highest-value occupied
landmark. With `env_args.mpe_climbing_spread_prefer_shared=True`, both score
the best landmark they occupy together. Without a shared landmark, lone
payoffs are unchanged. The setting works with either occupancy radius and
either UPDeT landmark encoding. At seed 1212 with the default radius, all
25 first moves give individual payoffs of -5 and +5 by default or +5 each
with shared priority. Gymma reports 0 by default or 10 with shared priority
under both reductions. Tests also compare observations, benchmark diagnostics,
model checkpoints and replay settings.

DoubleSpread counts both contacts by default when an agent overlaps both
landmarks. With `env_args.mpe_double_spread_unique_agents=True`, each agent
can count toward one landmark at most. The reward uses the largest achievable
smaller group. Tests compare all 256 four-agent contact patterns against
exhaustive assignments and exercise both Gymma reductions on every registered
team size. With seed 798 and four idle agents, just one reaches both landmarks.
The first Gymma reward changes from 1 to 0 when unique counting is enabled.

The start filters use those same scoring rules. At seed 171, four-agent
DoubleSpread skips two layouts by default or one with unique counting when
filtering is enabled. ClimbingSpread seed 1212 stays valid at a team score
of zero but needs a redraw with shared priority. Tests cover every registered
team size and goals earned on the first move in both tasks.

Gymma uses DoubleSpread's occupancy count once under both `sum` and `mean`.
The tests hold one agent at each landmark and vary the number of agents away
from both. The score stays at 1. An even split scores half the team size.

SimpleSpeakerListener also has one team score. At a listener-to-goal
distance of 1, both Gymma modes return -1. Tests check the squared distance
after movement and compare messages with the standalone simulator. Both
tasks retain standalone MPE's per-agent vector and benchmark. For all five
tasks, model and replay metadata distinguish current scalar units from old
vector reductions. New runs can switch between `sum` and `mean` on resume.

Model and replay tests verify that a missing opt-in matches its disabled
setting. Resuming training requires the same reward units and formula.

`tests.environments.test_mpe_seeding` exercises complete steps of the real particle-world core
with movement noise, communication noise, and both together. Noise uses the world's
owned generator, alongside scenario initialization. Equal world seeds and actions
therefore reproduce trajectories despite unrelated global NumPy draws and interleaved
worlds. Explicit reseeding restarts the stream; resetting agent state alone continues it.
Noise is disabled by default, and zero/None scales or inactive channels consume no draws.
Historical noisy trajectories driven by global NumPy state are not preserved.

Tests cover different seeds, reseeding, independent worlds, global RNG isolation,
noise scaling, communication widths, unchanged actions, and deterministic no-noise
dynamics. They load the complete production core without Gym registration or rendering
and run in every Python 3.8-3.14 core compatibility job, including NumPy 2. Existing
environment jobs separately exercise registered MPE tasks and wrapper integration.

```bash
python -m unittest tests.environments.test_mpe_seeding -v
```

## Box Pushing positions and reproducibility

`tests.environments.test_box_pushing_seeding` uses the real Box Pushing simulator and PyMARL
wrapper. It checks construction with the default seed, repeated explicit reset
seeds, distinct seeds, continuing reset sequences, backend action sampling,
interleaved environments, and independence from global NumPy draws. Fixed agent
and box layouts remain unchanged. Paired wrapper rollouts must reproduce exact
agent coordinates and orientations, observations, states, rewards, and endings.

The simulator validates both action indices before either agent acts.
A rejected joint action leaves the board and remaining budget unchanged
in both sequential and simultaneous movement modes.

The default initial observation reports an empty cell ahead for both agents.
With `env_args.observe_initial_cell=True`, the first observation and centralized
state use the normal cell sensor. Seeds 0, 1, 36 and 79 expose a wall, a
teammate, the large box and a small box respectively. A stationary first
action on the original task produces the same view. The opt-in takes no
action, uses no time or random draws, and leaves later transitions unchanged.
Keep this setting fixed when resuming training or restoring replay.

With `env_args.avoid_initial_overlap=True`, the simulator redraws both agents'
positions and orientations until they occupy distinct cells clear of all boxes.
Tests compare accepted starts and the next random draw with ordinary resets
from the same seed. Both halves of the large box count as occupied. The default
accepts the first draw. Fixed starts use no draws in either mode, and agents
can still share cells later in an episode.

Box Pushing computes one team score and returns it to both agents. The wrapper
counts it once. Fixed layouts check an idle step (−0.1), one or two wall
collisions (−5.1 or −10.1), one or two small deliveries (9.9 or 19.9), and
the joint push of the large box (99.9). A delivery on the last allowed step
still ends the task. The standalone simulator continues to return both copies.

Blocked moves leave the agent in place and cost 5 per blocked agent. Tests
push a small box onto a teammate at either wall on the registered 6x6 board.
They also check starts inside a box on the 4x4 board. Model and replay checks
reject the previous collision behavior and changes to the random start rule.

Agent zero moves first by default. A second forward action can advance
the same small box again if there is room. At the goal the agent finishes
moving and the box stays on the board. The team scores once even at the
step limit. Tests cover both small boxes on 4x4, both player orders on
6x6 and a two-cell delivery on 8x8. Sequential training and replay reject
older runs that could miss a delivery.

With `env_args.simultaneous_moves=True`,
both agents check the box positions at the start of the step. Seeds 695
and 8182 swap the same agents. When one delivers a small box and the other
enters its old cell from the side, the sideways move is blocked in either
order. The team earns 4.9 in both cases. Two agents pushing one small box
from the same cell move it once. Separate small boxes can still move in
the same step. Keep the movement setting fixed for model and replay restores.

Random columns span the configured width, with cell centers from `0.5` through
`width - 0.5`; the bottom three starting rows are unchanged. Bounds regressions
check construction plus 1,000 seeds and their next unseeded resets on 4x4, 6x6,
8x8, and 10x6 grids. They also exercise the formerly trapped seed-one agent with
real wrapper actions and verify the original 8x8 seed result remains unchanged.

The environment creates its own generator before the first agents are placed.
`reset(seed=n)` restarts this stream before sampling a layout; `reset()` and
`reset(seed=None)` continue it. `seed(None)` reports the existing seed without
rewinding or drawing. The backend's `action_space_sample()` shares this stream,
so reproducing a sequence requires the same reset and sampling calls. Random-start
sequences now follow the environment seed rather than the previous global NumPy
stream; historical random-start trajectories are not preserved.

These tests run in all eight Pixels/Waterworld/OpenGL configurations, covering
Python 3.8-3.14 and an additional Python 3.12/NumPy 2 configuration. Full environment
jobs repeat them with the complete dependency stack. Both retain
`box-pushing-seeding.log` in their compatibility artifacts. To run them directly:

```bash
python -m unittest tests.environments.test_box_pushing_seeding -v
```

## LBF v2 reproducibility

`tests.environments.test_lbf_seeding` exercises the real bundled LBF v2 simulator and registered
Gymma tasks. Player and food bound pairs, positions, and sampled levels use the
environment's own generator. Previous player positions are cleared before each
reset, preserving the player objects and their controllers. `reset(seed=n)` and
`seed(n); reset()` reproduce a fresh seeded episode; unseeded resets advance the
stream, and `seed(None)` leaves it unchanged. Global NumPy state is never consumed.

Identical bound pairs require no permutation draw, preserving existing initial
layouts for uniform configurations, including the registered defaults. Historical
heterogeneous layouts and subsequent resets that depended on stale occupancy are
not preserved. Level bounds remain paired, and force-cooperation and reward rules
are unchanged.

The regressions cover scalar/heterogeneous bounds, derived food levels, vector/grid
observations, repeated and interleaved resets, single-entity boundaries, global RNG
isolation, unchanged initial uniform layouts, and real wrapper rollouts. Actual food
collection checks normalized rewards and terminal precedence at the native cap.
They run in all eight Python/NumPy pixel configurations (Python 3.8-3.14 and the
extra Python 3.12/NumPy 2 job) and the full environment jobs, saving `lbf-seeding.log`.

```bash
python -m unittest tests.environments.test_lbf_seeding -v
```

## Spatial Gymma observations

The real environment tests compare LBF grid and RWARE image IDs with direct
simulator options in both versions. Clean Sacred processes train UPDeT on
an LBF grid and an RWARE image dictionary, then verify finite losses and
the task identity saved alongside replay. The UPDeT CPU tests also cover
equal-width grids and vectors, spatial offsets, edge padding, the 49-token
limit, observer isolation and gradient updates to the learned projection.
LBF vector tests override the number of food slots in both directions and
check the observer's fields and visibility masks even when an incorrect
food count would give another valid layout of the same width.

## Warehouse v1 reproducibility

`tests.environments.test_warehouse_seeding` checks the real bundled Warehouse v1 simulator and
the registered `rware:rware-tiny-2ag-hard-v1` task through its PyMARL wrapper.
Robot positions, headings, initial requests, and replacement requests after delivery
all use the environment's own generator. `reset(seed=n)` and `seed(n); reset()`
restart the same stream; `reset()` advances it and `seed(None)` leaves it unchanged.
Replaying the same seeds and actions is independent of unrelated global NumPy draws
and interleaved environments. Historical trajectories driven by global NumPy state
are not preserved.

The regressions cover all four native observation modes, complete wrapper rollouts,
real delivery rewards and replacement requests, subsequent resets, unique robot
positions and requests, and preservation of global NumPy state. They run in all
eight Python/NumPy pixel-job configurations and again in the full environment jobs,
with results saved as `warehouse-seeding.log`. To run them directly:

```bash
python -m unittest tests.environments.test_warehouse_seeding -v
```

`tests.environments.test_warehouse_observations` constructs registered dictionary and flattened
tasks with Gymnasium's checker enabled. With `msg_bits=0`, dictionary sensors expose
empty int8 arrays in zero-width Box spaces; the message key remains present and adds
no features. Gymma tests enumerate every command and message for zero through
three bits in v1, check the masks and verify the indices retained for replay.
Image-dictionary features follow the v1 carrying category through pickup and drop.
The full environment job also checks both versions with two bits. It verifies
what adjacent robots receive, message replacement and loss of visibility.
Image overrides reject messages before registration. Vector and dictionary
overrides on image task IDs restore communication in both versions. Checks
cover occupied/vacant cells, actual communication, space membership and flattening,
reset/step/reset, different sensor ranges and agent counts, and production Gymma
observations/state through both native and external truncation. The external
RWARE v2 dictionary tests compare normalized and integer positions against
native flat vectors, with messages enabled and disabled. On a rectangular
map, local and global images must align heading and load with robot occupancy
for all four headings, both image formats and both versions. Full-map tests
check cache reuse and invalidation across turns, resets, layer order changes
and spatial or channel padding. The v1 checks run
alongside the seeding tests in every Python/NumPy pixel and full environment job:

```bash
python -m unittest tests.environments.test_warehouse_observations tests.environments.test_warehouse_seeding -v
```

## Capture Target reproducibility

`tests.environments.test_capture_target_seeding` exercises the real Capture Target backend and
the registered `CaptureTarget-6x6-1t-2a-v0` task through its PyMARL wrapper. Agent
and target movement noise use the environment's own generator, alongside initial
positions, target decisions, observation flicker, and backend action sampling.
`reset(seed=n)` and `seed(n); reset()` restart that stream. Unseeded resets continue
it, and `seed(None)` reports the stored seed without rewinding or consuming a draw.

Invalid joint actions leave the native episode budget, positions and random
stream intact. Retrying with a valid action reproduces the reference rollout.
Debug output respects each agent's target visibility in both encodings.
Vector coordinates on one-cell axes stay at zero.

With `env_args.avoid_initial_capture=True`, Capture Target redraws both
agents and the target when all three already share a cell. It consumes
observation flicker on rejected layouts so seed 935 matches the second
unfiltered reset in either encoding. Seed 14 keeps one agent on target.
The default keeps all starts. The first move can still win the game.

The default evasive target tracks the agent currently closest in ordinary
Euclidean distance. `env_args.tgt_wrapped_distance=True` uses the shorter
offset across each axis for both agent selection and candidate scoring.
`env_args.tgt_avoid_all_agents=True` scores each candidate by its distance
to the closest agent at that cell. Staying put is one of the five choices.
The two options are independent. Random targets ignore them. Model and
replay checks reject changes to the effective escape policy during training.

Seeds 39 and 279 exercise opposite edges in both encodings. Seed 50 places
the target between two agents. With all-agent scoring it chooses west or
east using the same random stream regardless of agent order. A rectangular
board checks a third pursuer and the option to stay still.

With both options enabled and zero target movement noise on the 6x6
board, an agent must start on or next to the target for capture to be
possible. If neither agent can reach the target, they can cover at most
four of its five candidate cells within one step. The target will always
choose a cell outside their reach. Seed 10 permits a five-step capture.
At seed 5 the same three actions time out with zero target noise and
win with `env_args.tgt_trans_noise=0.1`.

At seed 34 with movement noise disabled, actions `[0, 1]` capture the target.
The native result is `[1.0, 1.0]` and the wrapper records 1.0. Without a
capture the reward stays zero, including on a timeout.

Capture Target and Box Pushing record `team_score` in the model and replay
metadata under `reward_scalarisation`. Both wrappers always use this scale.
Runs that summed the two copies need fresh training. The checkpoint tests
verify that an old model or replay cannot silently resume on the new scale.

The regressions check both noise sources separately and together, both observation
encodings, random and evasive target policies, interleaved environments, unrelated
global NumPy draws, and repeated/continuing reset sequences. Complete wrapper
rollouts compare coordinates, observations, centralized states, rewards, and endings.
Separate checks retain movement probabilities, stationary actions, grid wrapping,
real capture rewards, and terminal precedence at the collection limit.

Every movement sample consumes an owned draw, including zero-noise and stationary
actions. Reproduction requires the same seed and sequence of reset, step, backend
observation, and action-sampling calls. Historical trajectories that used global
NumPy for movement are not preserved; movement probabilities and task rules are.
The wrapper's cached observation/state accessors do not draw from this stream.

These tests run in all eight Python/NumPy pixel-job configurations (Python 3.8-3.14
and the extra NumPy 2 configuration), and again in the complete environment jobs.
Both retain `capture-target-seeding.log` in their compatibility artifacts. To run
them directly:

```bash
python -m unittest tests.environments.test_capture_target_seeding -v
```

## PyTorch CPU thread budgets

`torch_num_threads` controls PyTorch CPU intra-operation parallelism in the main
training process. `worker_torch_num_threads` controls it independently in each
parallel environment process. Both default to `1` and require positive integers;
booleans, fractional values, strings, and sentinel values are rejected. The limits
are independent of `batch_size_run`, which controls the number of environments.
They do not configure CUDA execution or NumPy/OpenCV thread pools.

The main limit is applied after Sacred resolves all configuration overrides, before
creating the runner and models. Each spawned worker applies its own limit before
initializing the environment. Direct runner callers must supply
`worker_torch_num_threads` and all three `worker_*_timeout` fields. Missing fields
raise a clear configuration error before any worker starts; defaults are defined
in `default.yaml`, not supplied silently inside the runner.

For command-line training, add `torch_num_threads=4 worker_torch_num_threads=1`
after `with`. For the Python API, put the same keys in `algo_args`. For CPU training,
benchmark main-process counts of `1`, `2`, and `4` while initially keeping workers
at `1`; increasing both counts can make them compete for the same CPU cores.

`tests.utilities.test_torch_utils` checks validation without changing the caller's thread
count. `tests.runners.test_parallel_workers` checks actual spawned-worker counts during
initialization and rollout, YAML defaults, parent/worker independence, and rejection
of invalid or missing settings before process creation. Six real algorithms still
perform finite optimizer updates. `tests.runtime.test_sacred_compatibility` exercises both
API and command-line overrides through real QMIX training, including persisted
configuration and the observed thread count when the environment is constructed.
These tests run in the existing Python 3.8-3.14 core matrix, including NumPy 2; the
worker tests also run with each complete simulator dependency stack.

## Parallel worker failures and cleanup

ParallelRunner uses a local `spawn` context without changing the application's global
multiprocessing setting. Every worker reports readiness; the parent closes its unused
child-side pipe copy immediately after spawning. Each operation has a tagged response,
including `render` and `save_replay`. Remote exceptions include the worker index,
command, and traceback. All workers are monitored while responses are consumed in the
original batch-slot order.

Three positive finite configuration values control waiting: `worker_startup_timeout`
(300 seconds), `worker_response_timeout` (120 seconds), and `worker_shutdown_timeout`
(5 seconds). Response budgets start when a command is submitted. Increase these
explicitly for unusually slow simulators or model initialization. One I/O thread per
worker handles full pipe sends/receives so a blocked write or partially transmitted
image cannot bypass the parent's deadline. Policy selection, batch updates, replay,
and learner calculations remain on their existing execution path.

Failures close the owned worker group, including partially initialized runners.
Shutdown first requests backend cleanup, then uses bounded terminate/kill escalation
for workers that remain stuck. An incomplete rollout is not returned for replay.
Cleanup is idempotent and reports backend close errors or surviving resources.

`tests.runners.test_parallel_workers` uses fresh interpreters and actual spawned processes.
It injects initialization/reset/step/metadata/render/replay/statistics/close exceptions,
partial startup, abrupt process death, parent EOF, hangs, interruption, a full outgoing
pipe, and a partial incoming message. For the partial frame alone, Windows uses a
socket-backed connection because its native named pipes preserve message boundaries.
Other cases retain native pipes. The POSIX case also verifies killing a worker
that ignores SIGTERM. Successful QMIX, MAVEN, EOI, HAPPO, MAT, and CommFormer rollouts
retain observation ordering, final-state/termination masks, returns, evaluation counts,
large payload bytes, and real optimizer updates. Every scenario checks processes,
parent I/O threads, pipes, and repeated cleanup.

```bash
python -m unittest tests.runners.test_parallel_workers -v
```

These tests run in the CPU suite across all eight Python/NumPy combinations, in
the Windows runtime jobs on Python 3.8 and 3.14, and with the complete dependency
stack on Python 3.8-3.14. CI retains
`parallel-workers/` reports and stdout/stderr. An outer subprocess deadline protects
the test workflow if the production timeout behavior regresses.

## Shared component contracts

Required runner settings and owned lifecycle fields use direct attribute access.
The worker regressions reject incomplete direct-runner arguments before allocating
resources. Rendering tests cover initialized cleanup state, failed construction,
reentrant close calls, and real interpreter shutdown. Checkpoint checks name each
algorithm's required networks explicitly, so a missing module cannot silently
disappear from the persistence test.

Dynamic lookups remain at declared lazy registry tables, genuine optional or
version-dependent external APIs, and existing bundled simulator interfaces. Their
absence checks must not be used as defaults for required framework configuration.

The public experiment API, registries, runner/controller/learner methods, and
`EpisodeBatch` remain the integration points. Common implementation details live
inside the existing package directories:

- `utils/learning/rl_utils.py` supplies n-step returns, masked GAE, and advantage statistics.
  The existing terminal, padding, final-bootstrap, and normalization conventions
  remain explicit arguments; each learner retains its own policy objective.
- `utils/learning/learner_utils.py` contains the common A2C/PPO value-critic update.
  `utils/learning/checkpoint_utils.py` shares state-file handling and hard target copies;
  learners retain their update schedules and checkpoint filenames.
- `components/data_processing/agent_inputs.py` builds local policy features and
  their declared widths. MAT and CommFormer share `TransformerController`, while
  their registered classes retain their existing public method signatures.
- Non-shared critics store their registered `ModuleList` children in a single
  PyTorch mapping with keys such as `critics.0...`. Lists of agent states are rejected.
- `utils/learning/exploration_utils.py` adapts each external explorer at its original
  training stage. MAVEN runs after collection, EOI before the policy update, and
  ICES afterward. EMC episodic-memory updates stay explicit in `run.py`.
- `utils/learning/training_utils.py` declares the shared episode fields, agent groups, and
  action preprocessing. Import these helpers from their utility modules; the old
  `components` helper files have been removed.
- Import MAVEN and ICES networks from `modules/auxiliary` and value-critic helpers
  from `utils/learning/learner_utils.py`. Environment factories load the selected backend
  when constructed, so public imports avoid optional simulators.

`test_modular_components` covers critic checkpoint mappings, normal PyTorch module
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
The fast suite runs on CPU. Algorithm-specific runner contracts use threads with real
pipes; separate worker lifecycle tests use actual spawned OS processes. Existing
simulator workflows cover environment integration. CUDA execution still requires a
GPU-equipped environment.

## Learning and simulator regressions

`tests.algorithms.test_learning_boundaries` uses real optimizers to check single-step
recurrence, legal policy support, graph learning across checkpoint restores, the EMC
Double Q target, MASER distance features and ICES padding invariance. The component and
runner suites check sliced replay, per-worker EOI decisions, terminal targets and
gradient-free collection. `tests.environments.test_simulator_dynamics` checks registered
layouts, movement and speech, observation values and interleaved Overcooked grids.
It compares Overcooked policy inputs with the joint planner and checks fractional
rewards, invalid actions, trajectory replay, file round trips and episode selection.
All bundled layout files round-trip as literal dictionaries, including the infinite
bonus in `tutorial_3`. The loader rejects expressions and non-dictionary files.
The trajectory checks cover both conventions for storing the final observation.

`tests.algorithms.test_eoi` checks the EOI modes in `pymarlzooplus/config/algs/eoi.yaml`. With
shaping, MAA2C receives each agent's identity bonus and QMIX receives the team
mean. The tests verify classifier updates, detached scores, valid observations,
unchanged task rewards and classifier checkpoint resumption. With exploration,
both runners exercise legal overrides during training and disable them in
evaluation. Only MAA2C needs to mask overridden decisions in the actor loss.
MAA2C defaults to shaping and QMIX defaults to exploration. In QMIX's
`auxiliary_gradient` mode, the tests distinguish replayed, live and delayed
Q-vectors. They check the gradient on legal actions, terminal and truncated
targets, unchanged mixer gradients and replay priorities, and resumed IVF updates.
The runner and image tests cover behavior Q-vectors and the scalar IVF encoder.

For `eoi_log_prob_mode`, the component tests check both classifier gradients
against FP64 references at ordinary probabilities, below 1e-8 and after FP32
underflow. A checkpoint saved with `original` restores the same identity rewards
and optimizer state under `logits`. In a controlled two-agent batch, the EOI
tests check which way each loss moves a confidently wrong prediction for every
supported combination of learner and EOI mode.

Run the additional simulator tests with the pixel-job dependencies and pytest.

```bash
python -m unittest tests.environments.test_simulator_dynamics -v
python -m pytest --import-mode=importlib -q pymarlzooplus/envs/robotics_warehouse_v1/tests pymarlzooplus/envs/lb_foraging_v2/tests
```

These references describe the objectives and implementations used for the checks.
The IPPO row links both the clipping implementation and the EPyMARL alternative.
The legal-action, padding and numerical safeguards below cover cases where the
reference implementation assumes a fixed action set or full trajectories.

| Paper | Implementation checked | Behavior tested in PyMARLzoo+ |
| --- | --- | --- |
| [ICES](https://proceedings.mlr.press/v235/li24aw.html) | [LXXXXR/ICES](https://github.com/LXXXXR/ICES/blob/2fcc47385b840a444e7f54c1b0fadfc9729b7d31/ICES_SMAC/src/learners/ices_nq_learner.py) | Learn global and masked-action state differences on the same valid pairs. Sample and score the intrinsic policy on the same legal support. |
| [EOI](https://proceedings.mlr.press/v139/jiang21g/jiang21g.pdf) | [EOI on SMAC](https://github.com/jiechuanjiang/EOI_on_SMAC/blob/ff0340688c0ad6bce923369ee83b37ff8fd4eedb/main.py) and [EOI PyMARL](https://github.com/jiechuanjiang/eoi_pymarl/blob/846dcd7a1726a19b388fe9360b1e753424d7f8a3/eoi_pymarl/src/runners/episode_runner.py) | Adapt MAAC shaping to MAA2C. Check QMIX's scalar IVF gradient against Section 3.3 and exploration against the authors' later code. Team-average shaping for QMIX is a PyMARLzooplus extension. |
| [EMC](https://proceedings.neurips.cc/paper/2021/file/1e8ca836c962598551882e689265c1c5-Paper.pdf) | [kikojay/EMC](https://github.com/kikojay/EMC/blob/ff0b6d0b3247eea8853b28ce692b0d82c9b5fdb6/pymarl/src/learners/qplex_curiosity_vdn_learner.py) | Keep the best observed raw return. For Eq. 7, transform its entire suffix with current reward moments before adding the immediate reward. |
| [MASER](https://proceedings.mlr.press/v162/jeon22a/jeon22a.pdf) | [Jiwonjeon9603/MASER](https://github.com/Jiwonjeon9603/MASER/blob/70ae469fb6b78e40e1192e05b8d1093af102667e/learners/maser_q_learner.py#L234) | Compare reward allocation in the released code and Eq. 4. Use cosine dissimilarity of utility vectors with unavailable coordinates zeroed. |
| [CDS](https://proceedings.neurips.cc/paper/2021/file/20aee3a5f4643755a79ee5f6a73050ac-Paper.pdf) | [lich14/CDS](https://github.com/lich14/CDS/blob/ad8b32ea5dc19ed858902a2701a5b7721c08f48d/CDS_SMAC/QPLEX-master-SC2/pymarl-master/src/learners/dmaq_qatten_learner.py) | Compare identity-scaled policies against the agent mixture. Normalize each policy over its legal actions before mixing. |
| [CommFormer](https://proceedings.iclr.cc/paper_files/paper/2024/hash/37c6d0bc4d2917dcbea693b18504bd87-Abstract-Conference.html) | [charleshsc/CommFormer](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/algorithms/mat/mat_trainer.py) | In decentralized bilevel training, each fifth PPO epoch trains edge scores through the attention mask. The released trainer clips model gradients only. Edge clipping is an opt-in extension. |
| [MAGIC](https://ifaamas.org/Proceedings/aamas2021/pdfs/p964.pdf) | [Trainer](https://github.com/CORE-Robotics-Lab/MAGIC/blob/0ad3a6126f46e475f8d46ab61e67fddbfe99e7d8/trainer.py#L52) and [communication rounds](https://github.com/CORE-Robotics-Lab/MAGIC/blob/0ad3a6126f46e475f8d46ab61e67fddbfe99e7d8/magic.py#L139) | Detach both recurrent states after each interval. The second round learns its own graph, reuses the first adjacency or uses all links when both graphs are complete. |
| [HAPPO](https://arxiv.org/pdf/2109.11251) | [Original trainer](https://github.com/PKU-MARL/TRPO-PPO-in-MARL/blob/7e2e4d85b6430482ab1a66b099a0f6ffc6876d9a/algorithms/happo_trainer.py#L61) and [HARL critic](https://github.com/PKU-MARL/HARL/blob/099d29e729a0d5796e141aaac2e862bd25ae0db7/harl/algorithms/critics/v_critic.py#L91) | Keep separate local actor inputs, centralized critic features and the time axis during sequential agent updates. Compare two statistics updates per minibatch in the original trainer with one in HARL. |
| [MAPPO](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html) | [marlbenchmark/on-policy](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/algorithms/r_mappo/r_mappo.py) | Keep policy and value references fixed during optimization. Use clipped Huber loss by default, as in Table 4 of the supplement. |
| [MADDPG](https://arxiv.org/pdf/1706.02275) | [openai/maddpg](https://github.com/openai/maddpg/blob/3ceefa0ada3ff31d633dd0bde8ff95213ce99be3/maddpg/trainer/maddpg.py) | Target actors supply the next joint action. `greedy` selects one legal action per agent by default. `gumbel_soft` uses OpenAI's discrete [soft categorical sample](https://github.com/openai/maddpg/blob/3ceefa0ada3ff31d633dd0bde8ff95213ce99be3/maddpg/common/distributions.py#L203-L205). |
| [COMA](https://arxiv.org/pdf/1705.08926) | [oxwhirl/pymarl](https://github.com/oxwhirl/pymarl/blob/c971afdceb34635d31b778021b0ef90d7af51e86/src/learners/coma_learner.py) | Count every valid agent in the critic reduction. Preserve the counterfactual baseline. |
| [IPPO](https://arxiv.org/pdf/2011.09533) | [rl_games](https://github.com/Denys88/rl_games/blob/68d53a346726a6d8cd9b5ff7464db9fcf6dd04d9/rl_games/common/common_losses.py#L4-L16) and [EPyMARL](https://github.com/uoe-agents/epymarl/blob/d905e55941786f7541b47cfd417ec01974567486/src/learners/ppo_learner.py) | Keep the rollout policy fixed. Use the maximum of the two squared losses as in rl_games. Disable clipping for EPyMARL's ordinary MSE. |
| [PPO](https://arxiv.org/pdf/1707.06347) | [openai/baselines](https://github.com/openai/baselines/blob/ea25b9e8b234e6ee1bca43083f8f3cf974143998/baselines/ppo2/model.py) | Compute the likelihood ratio against the stored behavior distribution. |

For EMC, let `G` be the best raw return and `D = 1 + gamma + ... + gamma^(h-1)`
its discounted reward count. A lookup under current moments uses
`(G - D * mean) / std`. A terminal successor has zero continuation. Truncation
does not invent a zero memory entry. The original [memory update](https://github.com/kikojay/EMC/blob/ff0b6d0b3247eea8853b28ce692b0d82c9b5fdb6/pymarl/src/components/episodic_memory_buffer.py)
operates on raw rewards. Setting `standardise_rewards=False` selects that scale.

The [CommFormer attention code](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/algorithms/mat/algorithm/cformer.py)
uses integer relation embeddings. Decentralized attention multiplies probabilities by
the floating graph mask so edge gradients survive the integer conversion. Full attention
has no such path and uses every epoch for the model. The paper does not prescribe
a warmup duration or edge learning rate.

The defaults `advantage_mode="per_agent"` and `critic_target_mode="gae"` follow
the released buffer and trainer. Each policy ratio uses its agent's GAE. Each
value is fitted to that agent's GAE return. Choosing `"joint"` averages the raw
advantages before standardization, equivalent to GAE with the mean baseline in
Eq. 5. Choosing `"td_target"` fits per-agent values to the one-step target in
Eq. 4. The policy still uses rollout GAE. Value clipping and the Huber setting
reported in Table 2 are independent of these two choices.

The default `bilevel_rollout_mode="shared"` gives both optimizers the same
rollout, as in the released trainer. Section 3.3.1 describes different rollouts.
Our `"separate"` option approximates that distinction within the same interaction
budget. When graph updates are scheduled, it reserves whole training episodes
once per batch using `graph_training_fraction` (default 0.25, or 4 of 16 episodes).
No evaluation episodes enter training. Each group standardizes its own advantages.
Only model episodes fit value statistics, and both groups use the same value scale.
The choice of `ppo_graph_mode` for scoring stored actions is independent of this split.

CommFormer restores the shared encoder, decoder weights, value statistics and
matching Adam moments. The checkpoint tests cover both vector and image policies
and reject obsolete decoder layers. Every rollout starts at epoch one, including
after a restore. The warmup counter in `edge_opt.th` advances once per nonempty
training batch. Restoring it keeps the next batch on the same graph schedule.
All loads require that count and an explicit critic target mode, even with
zero warmup. Tests remove each field and verify that a missing mode cannot
turn a TD checkpoint into a GAE run.
For TD training, `targets.th` stores the delayed graph critic and its normalization
snapshot at that same count. The target uses exact top-k edges. The default
`target_update_interval_or_tau=0.01` interpolates once per trained batch. An
integer above one copies the critic every specified number of trained batches.
Training resumes require the saved critic target mode. Evaluation uses the
online model alone.

The [SMAC runner](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/runner/shared/smac_runner.py#L49)
passes a zero-based rollout index into the trainer. The
[graph selection code](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/algorithms/mat/algorithm/cformer.py#L547)
uses dense scores through index 10. Our count of 11 reproduces this inclusive
threshold. The [SMAC script](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/scripts/train_smac.sh)
sets the model learning rate to 0.0005 and inherits the separate
[edge learning rate](https://github.com/charleshsc/CommFormer/blob/c6cd65ea0b902703284cb031b7df732c0ff8efa5/commformer/config.py#L231)
of 0.0001. Some maps override warmup or freezing. The general preset follows
the release defaults for those settings.

ICES clamps log scales before exponentiation and omits invalid rows from the variational
likelihood. The independent logging intervals report both predictors' current gradients.
