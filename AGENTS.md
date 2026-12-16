# Instructions for repository contributors and coding agents

Read this file before changing the repository. It applies to every directory unless
a more specific `AGENTS.md` adds local guidance. Follow the user's task and preserve
unrelated work already present in the checkout.

## README approval

- Edit the root `README.md` only when the user explicitly requests the change.
  Limit edits to the requested sections and any directly affected links.
- If a critical correction is needed outside that scope, explain the risk and
  ask the user first. Wait for explicit approval before editing the README.
- Keep routine implementation notes beside the relevant code or configuration.
  This rule also applies during refactors, file moves and documentation updates.

## Preserve the PyMARL structure

- Keep the existing flow: configuration and registries select environments, runners,
  controllers/agents, replay buffers, learners, critics, mixers, and explorers.
  `EpisodeBatch` remains the shared rollout/replay representation.
- Extract repeated implementation into the existing package directories. Keep
  algorithm objectives, update schedules, and algorithm-specific choices explicit.
  Avoid introducing another framework or a broad inheritance hierarchy for reuse.
- Preserve public names, registry keys, configuration defaults, tensor layouts,
  checkpoint filenames, and supported legacy checkpoint formats unless the task
  explicitly requires changing them. Add compatibility coverage when necessary.
- Keep optional simulator, rendering, experiment, and pretrained-model dependencies
  lazy. Importing an algorithm component must not require unrelated environments.

## Type annotations, docstrings, and explanatory comments

- Give every new or modified function and method explicit parameter and return
  annotations, including callbacks, variadic arguments, and `__init__ -> None`.
  Annotate meaningful class attributes and constructor parameters. `self` and `cls`
  do not need annotations. Classes themselves have no return-type annotation.
- Prefer accurate concrete types, `Optional`, `Union`, and typed containers over
  `Any`. Use `Any` only at genuinely heterogeneous configuration, checkpoint, or
  extension boundaries; describe the expected contents in the docstring.
- Prefer explicit attribute access and declared interfaces so required fields and
  methods are visible to readers and tooling. Initialize owned attributes and
  resolve configuration defaults during setup, then access them directly.
- Minimize `getattr` and `hasattr`. Reserve them for genuinely optional external
  capabilities or documented backward-compatibility boundaries, and explain why
  an attribute may be absent. Required fields should fail clearly when missing;
  do not silently substitute defaults that hide misspellings or incomplete setup.
  Do not invent compatibility fallbacks for hypothetical callers; require the
  current configuration schema unless legacy support is explicitly established.
  Do not replace these calls with `__dict__`, `vars`, or broad exception handling
  merely to reduce their count; make the underlying contract explicit instead.
- Preserve Python 3.8 compatibility. Follow the existing `typing` conventions and
  use postponed annotations and `TYPE_CHECKING` for imports needed only by types,
  particularly when an import would create a cycle or load an optional dependency.
- Write detailed, accurate Google-style docstrings for new or modified functions,
  methods, and classes. Explain the purpose and contract, not just the function name.
  Include `Args`, `Returns` (or `Yields`), and relevant `Raises` sections. For classes,
  describe constructor inputs, significant attributes, ownership, and responsibilities.
- For tensor operations, document axis meanings/shapes, relevant dtype/device
  requirements, broadcasting, masking, terminal versus time-limit behavior, and
  gradient ownership. State mutations, optimizer steps, checkpoint effects, and
  resource cleanup where they affect the caller.
- Add explanatory comments around mathematical choices, reshaping, detach/no-grad
  boundaries, target updates, replay alignment, and resource lifetimes. Explain
  assumptions and why the implementation is correct. Do not narrate obvious syntax
  or add repeated boilerplate that obscures the algorithm.
- Update annotations, comments, and docstrings together when behavior changes.
  Apply the same standards to test fixtures and regression tests you add or modify.
- Put explanations next to the relevant class, function, or calculation. Do not
  add generic introductory summaries at the beginning of Python files. Retain
  required copyright/licence notices and source attributions.
- Mark long orchestration blocks (especially checkpoint loading, training,
  evaluation, and saving) with paired dashed banners, such as
  `# ---------------- Section title ---------------- #` and
  `# -------------- End Section title -------------- #`. Repeat the full title at
  the end, align both comments with the block, and fit banners within 100 columns.
  Use this visible convention instead of `# region` / `# endregion`. Group related
  statements; explain isolated statements when the separation is meaningful.
- Reuse `utils/torch_utils.py` when its device, initialization, loss, or update
  contract matches the operation. Preserve dtype changes, explicit device indices,
  returned tensor objects, and in-place controller behavior when replacing calls.

## Import order

After any required source notices and `from __future__` imports, use these groups,
separated by one blank line:

1. Python standard library, such as `copy`, `os`, `pathlib`, and `typing`.
2. Installed third-party packages, such as NumPy, PyTorch, Pyro, and Gymnasium.
3. This project's imports: `pymarlzooplus`, followed by test-package imports in tests.

Keep ordering consistent within each group. Use the same grouping inside
`TYPE_CHECKING` blocks. Keep deliberate local/lazy imports local; do not make an
optional dependency eager merely to reorder imports. Preserve aliases and documented
compatibility re-exports. Existing formatting uses a 100-character line length.

## Line breaking and spacing

- Keep short calls and signatures on one line when they fit clearly within 100
  columns. When splitting them, put each argument or parameter on its own line,
  indent continuations by four spaces, and align the closing delimiter with the
  start of the statement. Use trailing commas in multiline argument lists.
- Keep a string and its `.format(...)` call together. If the enclosing call is too
  long, break around its arguments instead of placing `.format` on a detached line.
- Keep short parameter-specific comments beside the parameter they describe,
  especially in configuration files. Include units and relevant constraints there
  when they fit within 100 columns. Put longer explanations directly above that
  parameter; reserve shared comment blocks for guidance that applies to the group.
- Lay out multiline collections with one logical item per line. Keep each small
  tuple or related value group together when it fits, and avoid deeply aligned
  continuation columns that make nesting hard to follow.
- Use blank lines between distinct logical stages, not between every statement.
  Review the rendered diff for wrapping and indentation, including tests and
  fixtures; staying under the line-length limit alone is not sufficient.

## Numerical and lifecycle contracts

- Preserve action-availability masks, filled/padding masks, bootstrap observations,
  terminal/time-limit distinctions, and the ordering of explorer update stages.
- Keep rollout state, target parameters, detached learning targets, and trainable
  parameters separate. Verify finite values and actual parameter updates when
  changing a learning path; a shape-only assertion is insufficient.
- Keep replay samples, episode priorities/importance weights, and EMC memory aligned.
  Maintain device/dtype behavior for vector and raw-image observations.
- Close owned environments, pipes, and worker processes on errors, interrupts, and
  early returns. Cleanup should be repeatable and worker waits bounded.
- Consider boundary cases such as a training budget shorter than one episode,
  unequal episode lengths, evaluation-only runs, and checkpoint restoration.

## Test organization

- Place tests in the folder for the behavior they own; do not add `test_*.py` files
  directly under `tests/`. Keep Python-version differences in the CI matrix rather
  than copying test cases into version-specific directories.

| Folder | Responsibility |
| --- | --- |
| `tests/algorithms/` | Learner objectives, algorithm configurations, returns and checkpoints |
| `tests/components/` | Agents, critics, mixers, buffers, selectors, normalization and explorers |
| `tests/environments/` | Simulator/wrapper APIs, seeding, spaces and episode endings |
| `tests/images/` | Observation pixels, trainable/frozen encoders and image layouts |
| `tests/runners/` | Rollout collection, worker communication, timeouts and cleanup |
| `tests/runtime/` | Startup, configuration, search, packaging and training/evaluation entry points |
| `tests/plotting/` | Metrics, result aggregation, plots and LaTeX tables |
| `tests/rendering/` | Real display pixels, windows and renderer lifecycle |
| `tests/utilities/` | Shared numerical, timing and logging helpers |
| `tests/infrastructure/` | Test collection, suite wiring and workflow contracts |
| `tests/helpers/` | Reusable Python fixtures and child-process probes |
| `tests/fixtures/` | Static test inputs such as search configuration YAML |

- Keep tests with the component they exercise, including regressions. Use descriptive
  `test_<behavior>.py` names rather than issue numbers. Tests covering a whole learner
  update belong under algorithms even when they exercise several component types.
- Put new reusable fixtures in `tests/helpers/`; do not add cross-test imports just
  to share fixture code. Keep one-off fixtures beside their test. Use
  `tests.helpers.paths` for repository/test-data paths in new code.
- Keep the root test directory for documentation, dependency manifests, coverage
  configuration and suite/catalog entry points. `python -m tests.run_core_tests`
  remains the simulator-independent CPU entry point; do not replace it with broad
  discovery that imports optional simulators or starts integration training.
- Every test module must be in `tests.run_core_tests.MODULES` or an explicit CI
  invocation with its required dependencies. Add new CPU modules to the core suite;
  wire simulator, display, pretrained-model and training tests into the appropriate
  integration jobs. Maintain the collection/workflow checks under infrastructure.
- When moving a file, update dotted imports, subprocess module names, file-based
  loaders, fixture paths, workflow commands/path filters and documentation together.
  Verify that existing collected test cases are preserved before adding new cases.
- Keep version-specific environment API workflows as thin callers of
  `.github/workflows/test_environment_api.yml`. Add supported versions to those
  entry points and the Python/NumPy matrix, reusing setup rather than copying it.
  Shared helpers and test dependencies must be included in relevant workflow filters.
- Add behavioral coverage for missing components, not import-only or shape-only
  assertions. Keep optional service transports in memory during unit tests; real
  integration jobs own their external dependencies and must report missing ones.

## Verification and CI

- Read `tests/README.md` for the coverage map and dependency setup. Use the existing
  behavioral fixtures and real models/optimizers where practical.
- For a bug fix, reproduce the failure and add a focused regression when warranted.
  Do not hide failures by skipping tests, weakening assertions, or extending a
  timeout without addressing the cause.
- Run focused tests first. For shared runtime changes, run the CPU suite with
  `python -m tests.run_core_tests`. A single algorithm can be checked with
  `python -m unittest tests.algorithms.test_algorithm_matrix.Test_qmix -v` (replace `qmix`).
- Simulator integration is covered separately by `test_algo_*.yml`, which calls
  `.github/workflows/test_training_framework.yml`. Run the relevant simulator
  workflow when changing environment integration or subprocess behavior. The CPU
  fixtures alone do not validate simulator startup, CUDA, or research convergence.
- Adding an algorithm/component requires its registry/configuration entry and
  behavioral coverage. Keep the automatically discovered algorithm catalog and
  existing reusable workflows consistent; avoid copying workflow setup.
- For changes limited to documentation, annotations, and import order, use syntax,
  import/lazy-loading, and existing relevant checks. Do not invent tests that only
  repeat docstring text or annotation spelling. Do not add a blanket formatter or
  type-checker requirement that the existing repository does not satisfy.
- Before finishing, review the diff for unrelated edits, missing annotations,
  stale documentation, import order, compatibility, and accidental generated files.
  Report the tests actually run and distinguish passing, pending, skipped, and
  blocked checks. Never describe pending workflows as passed.

## Branch cleanup

- After a successful merge, delete the task branch you created once its current
  head is verified to be fully included in `main`. Recheck the branch head before
  deletion so commits added after the reviewed merge are not lost.
- Keep `main`, protected branches, branches owned by others, and branches with
  unmerged work. A completed PR alone is insufficient if its branch gained commits.
