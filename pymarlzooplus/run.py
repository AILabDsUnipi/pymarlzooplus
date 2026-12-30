from __future__ import annotations

import datetime
import logging
import os
import pprint
import sys
import time
from types import SimpleNamespace
from types import SimpleNamespace as SN
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Union

import torch as th

from pymarlzooplus.components.buffers import REGISTRY as buffer_REGISTRY
from pymarlzooplus.components.buffers.emc_buffer import EpisodicMemoryBuffer
from pymarlzooplus.components.buffers.per_buffer import replay_beta
from pymarlzooplus.components.buffers.regular_buffer import EpisodeBatch
from pymarlzooplus.controllers import REGISTRY as mac_REGISTRY
from pymarlzooplus.learners import REGISTRY as le_REGISTRY
from pymarlzooplus.modules.explorers import REGISTRY as explorer_REGISTRY
from pymarlzooplus.runners import REGISTRY as r_REGISTRY
from pymarlzooplus.utils.learning.exploration_utils import make_explorer_hooks
from pymarlzooplus.utils.learning.training_utils import build_episode_scheme
from pymarlzooplus.utils.logger_utils import Logger
from pymarlzooplus.utils.plotting.plot_utils import plot_single_experiment_results
from pymarlzooplus.utils.runtime.config_utils import (
    ON_POLICY_LEARNERS,
    resolve_image_encoding,
    validate_algorithm_config,
    validate_device_flags,
    validate_replay_config,
    validate_run_settings,
)
from pymarlzooplus.utils.runtime.path_utils import safe_path_component, select_checkpoint
from pymarlzooplus.utils.runtime.sacred_utils import prepare_sacred_import
from pymarlzooplus.utils.runtime.time_utils import time_left, time_str
from pymarlzooplus.utils.torch_utils import to_cuda

if TYPE_CHECKING:
    from sacred.run import Run

    from pymarlzooplus.runners.episode_runner import EpisodeRunner
    from pymarlzooplus.runners.parallel_runner import ParallelRunner


def run(_run: Run, _config: Dict[str, Any], _log: logging.Logger) -> None:
    """Prepare logging and device settings, run the experiment, and finalize outputs.

    TensorBoard tokens use portable directory components and microsecond timestamps.
    Original experiment/environment labels remain in configuration and logging metadata.
    Automatic plots use the completed training or evaluation history in memory.
    W&B resumes a saved training run only after local checkpoint restoration succeeds.
    It reports success only after training or evaluation and plotting both complete.
    TensorBoard and W&B are finalized on success, exceptions and interrupts
    before control returns to Sacred.

    Args:
        _run (Run): Sacred run with a FileStorageObserver for persistent results.
        _config (Dict[str, Any]): Experiment settings, adjusted by ``args_sanity_check``.
        _log (logging.Logger): Console logger supplied by Sacred.

    Returns:
        None: No value is returned.

    Raises:
        ValueError: A run flag, recording, checkpoint or W&B continuation is invalid,
            or the selected training checkpoint has already reached the step budget.
    """

    # Direct users of run() need the same import preparation as the public API.
    prepare_sacred_import()
    from sacred.observers import FileStorageObserver

    # --------------------------- Experiment configuration and logging --------------------------- #
    # Locate the Sacred output directory shared by checkpoints, logs, and plots.
    assert _run.observers, "No observers defined!"
    file_storage_observer_idx = -1
    for observer_idx, observer in enumerate(_run.observers):
        if isinstance(observer, FileStorageObserver):
            file_storage_observer_idx = observer_idx
            break  # Successfully identified the observer as FileStorageObserver
    assert file_storage_observer_idx > -1, "File storage observer is not defined!"
    results_dir = _run.observers[file_storage_observer_idx].dir

    # setup loggers
    logger = Logger(_log)
    _log.info("Saving to FileStorageObserver in '{}'".format(results_dir))

    # check args sanity
    _config = args_sanity_check(_config, _log)

    # Get arguments from config
    args = SN(**_config)
    validate_run_settings(args)
    args.device = "cuda" if args.use_cuda else "cpu"
    args.device_cnn_modules = "cuda" if args.use_cuda_cnn_modules else "cpu"
    args.results_path = results_dir

    # Pin one directory for the learner and logger. Another process can publish a
    # newer checkpoint between selecting the model and opening its W&B history.
    model_path = None
    if args.checkpoint_path:
        model_path = select_checkpoint(args.checkpoint_path, args.load_step)

    # Print out config
    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config, indent=4, width=1)
    _log.info(experiment_params + "\n")

    # Encode only directory labels; retain the actual environment ID for metadata and plots.
    try:
        map_name = _config["env_args"]["map_name"]
    except:
        map_name = _config["env_args"]["key"]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment_label = safe_path_component(str(_config["name"]))
    environment_label = safe_path_component(str(map_name))
    unique_token = f"{experiment_label}_seed{_config['seed']}_{environment_label}_{timestamp}"
    args.unique_token = unique_token

    # ------------------------- End Experiment configuration and logging ------------------------- #

    # --------------------------- Training and output finalization --------------------------- #
    def start_wandb() -> None:
        """Open the run associated with this invocation's selected checkpoint.

        Returns:
            None. The logger owns any opened handle through plotting and finalization.
        """
        logger.setup_wandb(args, _config, map_name, results_dir, checkpoint=model_path)

    # Fresh training and standalone evaluation own separate runs from the start.
    # Reopening an existing run changes its status even before the first metric.
    # Keep it closed until the learner, explorer and any replay have all loaded.
    exit_code = 1
    try:
        if args.use_tensorboard:
            logger.setup_tb(os.path.join(args.local_results_path, "tb_logs", unique_token))
        resume_wandb = None
        if model_path is None or args.evaluate or args.save_replay or args.save_video:
            start_wandb()
        elif args.wandb["enable"]:
            # A parallel runner can add runtime objects to env_args. Keep the original
            # Sacred configuration available to the delayed SDK initialization.
            args.env_args = args.env_args.copy()
            resume_wandb = start_wandb
        logger.setup_sacred(_run)
        run_sequential(
            args=args,
            logger=logger,
            model_path=model_path,
            resume_wandb=resume_wandb,
        )

        # Sacred's final heartbeat runs after this callback returns. The files can
        # still be missing or stale, but logging has finished for both training and
        # standalone evaluation. Copy each list of scalars and its matching steps.
        history = {key: values.copy() for key, values in logger.sacred_info.items()}
        _log.info("Creating plots ...")
        plot_single_experiment_results(
            results_dir,
            algo_name=_config["name"],
            env_name=map_name,
            results_data=history,
        )
        exit_code = 0
    finally:
        # A failed restore can leave only TensorBoard open. Release both backends
        # and preserve the experiment's exit status for W&B, including interrupts.
        try:
            logger.finish_tb()
        finally:
            logger.finish_wandb(exit_code=exit_code)
    # ------------------------- End Training and output finalization ------------------------- #


def evaluate_sequential(
    args: SimpleNamespace,
    runner: Union[EpisodeRunner, ParallelRunner],
) -> int:
    """Collect evaluation episodes and optionally record each trajectory or video.

    The episode budget is resolved before logging to at least one full collection
    batch. Each runner call collects ``runner.batch_size`` episodes,
    using ``test_mode=True`` for evaluation statistics and action selection.
    MAVEN optionally repeats the full budget with uniform skills. The ordinary
    pass finishes first, so the same checkpoint runner can be reused without
    mixing its two metric histories. Neither pass updates the learned bandit.

    Args:
        args (SimpleNamespace): Merged experiment settings, including the normalized
            ``test_nepisode`` budget and separate trajectory and video options.
        runner (Union[EpisodeRunner, ParallelRunner]): Episode collector owning the
            environment instances, controller, and environment-step counter.

    Returns:
        Total episodes collected across all passes. Uniform trajectories and
        videos are saved under uniform_skills/ with their own episode numbering.

    Raises:
        RuntimeError: An enabled video recording cannot be rendered or encoded.
    """

    from copy import copy

    from pymarlzooplus.utils.runtime.evaluation import evaluation_batch_count, evaluation_passes

    n_test_runs = evaluation_batch_count(args.test_nepisode, runner.batch_size)
    passes = evaluation_passes(args)
    for uniform_skills in passes:
        options = {"uniform_skills": True} if uniform_skills else {}
        output = args
        if uniform_skills and (args.save_video or args.save_replay):
            # Keep filenames stable for the ordinary pass and never overwrite
            # its artifacts or redirect the experiment's main result directory.
            output = copy(args)
            output.results_path = os.path.join(args.results_path, "uniform_skills")

        for collection in range(n_test_runs):
            first = collection * runner.batch_size + 1
            if args.save_video:
                from pymarlzooplus.utils.media.recording import record_videos

                with record_videos(output.results_path, first, args.video_fps) as video:
                    batch, _ = runner.run(test_mode=True, video=video, **options)
            else:
                batch, _ = runner.run(test_mode=True, **options)
            if args.save_replay:
                from pymarlzooplus.utils.media.recording import save_trajectories

                save_trajectories(output, batch, first, runner.t_env, runner.worker_seeds)
            # Release our GPU batch reference before the next reset.
            del batch

        if args.save_replay:
            # Give external simulators their native replay callback after each pass.
            runner.save_replay()
    return len(passes) * n_test_runs * runner.batch_size


def run_sequential(
    args: SimpleNamespace,
    logger: Logger,
    model_path: Optional[str] = None,
    *,
    resume_wandb: Optional[Callable[[], None]] = None,
) -> None:
    """Assemble the PyMARL components and drive collection and optimization.

    On normal completion, log ``training_time_seconds`` for this invocation's training
    loop, including collection, learning, evaluation, and checkpoint saving. Component
    initialization, checkpoint loading, environment cleanup, and final plotting are
    excluded. The last collection triggers evaluation after all its updates and
    a summary at the actual training step, even if it exceeds the budget.
    Standalone evaluation logs the completed episode count at the checkpoint step.
    Full replay resumes continue test streams, reporting windows, console averages
    and save intervals. Fresh runs and model-only restores start new reporting windows
    and evaluate and save (when enabled) after their first collection.
    New numeric checkpoint directories appear only after every writer succeeds.

    Args:
        args (SimpleNamespace): Configuration namespace, augmented in place with environment
            sizes.
        logger (Logger): Shared logger used by runners, learners, and explorers. The buffer
            scheme includes one extra timestep for the final observation. Controllers are
            shared between the runner and learner: collection updates their recurrent state,
            while learners initialize their own replay unrolls. PER-enabled learners receive
            one importance weight per sampled episode and return replacement priorities. EMC
            additionally receives episodic memory. Checkpoint-only evaluation exits before
            the training loop.
        model_path: Numeric checkpoint directory resolved by run() for W&B and the learner.
            Direct callers can leave this unset to resolve the requested step here.
        resume_wandb: Open the selected training history after local restoration and
            before collection. Direct callers can supply an already configured logger.

    Returns:
        None: Every runner created by this invocation is closed on exit.

    Raises:
        FileNotFoundError: A model component or a required training file is missing.
            Training resumes need episodes.txt and, when enabled, replay_buffer.npz.
        FileExistsError: A checkpoint already occupies the destination step.
        ValueError: The selected training checkpoint has reached or exceeded t_max,
            the checkpoint directory, episode count, recording options or replay
            configuration is invalid, or images exceed the pixel budget.
    """

    from contextlib import ExitStack, nullcontext

    validate_algorithm_config(args)
    validate_replay_config(args, le_REGISTRY[args.learner])
    evaluating = args.evaluate or args.save_replay or args.save_video
    if args.save_video and args.env == "pettingzoo":
        # The RGB viewer can still display frames when interactive render is enabled.
        args.env_args["render_mode"] = "rgb_array"

    # ---------------- Checkpoint selection ---------------- #
    episode = 0
    if args.checkpoint_path:
        if model_path is None:
            from pymarlzooplus.utils.runtime.path_utils import select_checkpoint

            model_path = select_checkpoint(args.checkpoint_path, args.load_step)
        timestep_to_load = int(os.path.basename(model_path))
        if not evaluating:
            # t_max includes steps already collected. The nearest saved step can
            # exceed load_step, and zero selects the latest available checkpoint.
            if timestep_to_load >= args.t_max:
                raise ValueError(
                    f"Cannot resume training from checkpoint step {timestep_to_load} "
                    f"with t_max={args.t_max}. Set t_max above {timestep_to_load} "
                    "or use evaluate=True for evaluation only."
                )
            counter = os.path.join(model_path, "episodes.txt")
            with open(counter, encoding="ascii") as saved:
                count = saved.read().strip()
            if not count.isdecimal():
                raise ValueError(f"Expected a nonnegative episode count in {counter}")
            episode = int(count)
    # -------------- End Checkpoint selection -------------- #

    runner = r_REGISTRY[args.runner](args=args, logger=logger)
    evaluation_cleanup = ExitStack()
    buffer = None

    try:
        # --------------- Component construction and shared rollout/replay schema ---------------- #
        # Environment metadata determines storage and network dimensions before
        # any controller or learner is constructed.
        env_info = runner.get_env_info()
        args.n_agents = env_info["n_agents"]
        args.n_actions = env_info["n_actions"]
        args.state_shape = env_info["state_shape"]
        args.unit_dim = env_info["obs_shape"]
        args.episode_limit = env_info["episode_limit"]

        # Declare storage axes and preprocessors before constructing networks.
        # Transition fields use [episode, time, ...]; grouped fields additionally
        # carry an agent axis. EpisodeBatch creates the reserved filled mask and
        # the configured preprocessing derives actions_onehot from actions.
        scheme, groups, preprocess = build_episode_scheme(args, env_info)

        ec_buffer = None
        on_policy = args.learner in ON_POLICY_LEARNERS
        # The sampler would return the complete collection in the same order.
        # Keep a real ring for warm-up, partial checkpoints and uneven collections.
        direct = (
            on_policy
            and args.batch_size_run == args.batch_size
            and args.replay_burn_in_episodes <= args.batch_size_run
            and not args.prioritized_buffer
            and not args.save_replay_buffer
            and args.replay_compression in ("auto", "none")
        )
        if evaluating:
            from pymarlzooplus.components.buffers.replay_budget import check_evaluation_memory

            # The runner still reserves a complete rollout when no replay exists.
            check_evaluation_memory(args, scheme)
        else:
            from pymarlzooplus.components.buffers.replay_storage import replay_scheme

            storage_scheme = replay_scheme(args, scheme, on_policy, direct)
        if evaluating or direct:
            # Build the derived schema without allocating any training episodes,
            # priority trees, or episodic memory. The runner owns its live batch.
            buffer = EpisodeBatch(
                scheme, groups, 0, args.episode_limit + 1, preprocess=preprocess
            )
        else:
            # Only prioritized replay needs an exponent for the sampling probabilities.
            buffer_options = {}
            if args.prioritized_buffer:
                buffer_options["alpha"] = args.prioritized_buffer_alpha
            buffer = buffer_REGISTRY[args.prioritized_buffer](
                storage_scheme,
                groups,
                args.buffer_size,
                args.episode_limit + 1,
                preprocess=preprocess,
                device="cpu" if args.buffer_cpu_only else args.device,
                burn_in_period=args.replay_burn_in_episodes,
                **buffer_options,
            )

            # In the case of EMC, episodic memory stores returns for the auxiliary value loss.
            if args.name == "emc":
                ec_buffer = EpisodicMemoryBuffer(args, scheme)

        # Build the controller first; the runner and learner share this instance.
        mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

        # External explorers add algorithm-specific collection/learning stages.
        has_explorer = args.has_explorer
        explorer = None
        if has_explorer is True:
            explorer = explorer_REGISTRY[args.explorer](
                scheme, groups, args, env_info["episode_limit"], logger
            )

        # Bind storage and policy/exploration objects to the environment runner.
        runner.setup(
            scheme=scheme, groups=groups, preprocess=preprocess, mac=mac, explorer=explorer
        )

        # Connect the learner and controller before any evaluation or collection.
        learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
        if has_explorer is True:
            learner.explorer = explorer
        # The runner and learner share this controller instance. Some controllers
        # need the learner-owned critic when collecting values and recurrent state.
        mac.learner = learner
        explorer_hooks = make_explorer_hooks(args.explorer, explorer)

        if args.use_cuda:
            to_cuda(learner)
        # ------------- End Component construction and shared rollout/replay schema -------------- #

        # ------------------- Checkpoint loading and evaluation-only execution ------------------- #
        # This entire block is optional; ordinary training starts after its end marker.
        if args.checkpoint_path:
            logger.console_logger.info("Loading model from {}".format(model_path))
            learner.load_models(model_path)
            if has_explorer is True:
                explorer.load_models(model_path)
            runner.t_env = timestep_to_load

            if evaluating:
                runner.log_train_stats_t = runner.t_env
                evaluated_episodes = evaluate_sequential(args, runner)
                logger.log_stat("episode", evaluated_episodes, runner.t_env)
                logger.print_recent_stats()
                logger.console_logger.info("Finished Evaluation")
                return

            # Resume the episode clock independently of the interaction count.
            # Restored replay rows already carry their original mixing weights.
            if args.learner == "coma_learner":
                mac.coma_exploration.episodes = episode

        # ----------------- End Checkpoint loading and evaluation-only execution ----------------- #

        from pymarlzooplus.utils.runtime.evaluation import (
            EvaluationStreams,
            PeriodicEvaluation,
            preserve_training_rng,
        )
        from pymarlzooplus.utils.runtime.training_progress import TrainingProgress

        def setup_evaluation(stream: EvaluationStreams) -> None:
            """Connect an independent collector to the live policy.

            Args:
                stream: Pass whose random generators are active during setup.

            Returns:
                None. The cleanup stack owns the runner even if setup or
                checkpoint restoration fails after workers have started.
            """
            options = {}
            if args.runner == "parallel" and args.env == "pettingzoo":
                options["shared_encoder"] = runner.image_encoder
            stream.runner = r_REGISTRY[args.runner](args=stream.args, logger=logger, **options)
            evaluation_cleanup.callback(stream.close)
            stream.runner.setup(
                scheme=scheme,
                groups=groups,
                preprocess=preprocess,
                mac=mac,
                explorer=explorer,
            )

        evaluation = PeriodicEvaluation(args, runner.batch_size, setup_evaluation)
        progress = TrainingProgress(args.learner, learner)
        if args.checkpoint_path and args.save_replay_buffer:
            from pymarlzooplus.components.buffers import replay_checkpoint

            replay_checkpoint.load_replay_buffer(
                model_path,
                buffer,
                args,
                ec_buffer,
                runner=runner,
                evaluation=evaluation,
                progress=progress,
            )
            logger.restore_console_history(progress.console)

        if model_path is not None and resume_wandb is not None:
            # Replay and MAVEN can restore process-wide RNGs. SDK startup must not
            # consume their next samples or count toward measured training time.
            with preserve_training_rng():
                resume_wandb()

        # Elapsed time and throughput describe only this invocation, even if the
        # previous report or evaluation predates the restored checkpoint.
        last_progress_step = runner.t_env

        start_time = time.time()
        last_time = start_time

        logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

        # ------------------------------------ Training loop ------------------------------------- #
        # A monotonic clock measures elapsed time independently of system-clock adjustments.
        training_start_time = time.perf_counter()
        while runner.t_env < args.t_max:
            # Collection produces B episodes with T+1 observations and T transitions.
            episode_batch, episode_return = runner.run(test_mode=False)

            # In the case of MAVEN, train the explorer.
            explorer_hooks.after_collection(episode_batch, episode_return, runner.t_env)

            # In the case of EMC, add every episode in the collection batch to memory.
            if args.name == "emc":
                ec_buffer.update_ec(episode_batch)

            # Update replay buffer
            if not direct:
                buffer.insert_episode_batch(episode_batch)

            # ------------------- Replay sampling and learner/explorer updates ------------------- #
            # At interval zero, replay draws and ICES world fits can repeat a
            # metric at this same t_env. Close the group before any evaluation,
            # console summary or checkpoint. Positive intervals keep their own
            # per-learner clocks and the usual immediate logging path.
            group_updates = args.learner_log_interval == 0 and (
                args.training_updates_per_collection > 1 or args.name == "ices"
            )
            with logger.collect_update_stats() if group_updates else nullcontext():
                for _ in range(args.training_updates_per_collection):
                    if direct or buffer.can_sample(args.batch_size):
                        if direct:
                            episode_sample = episode_batch
                        elif args.prioritized_buffer:
                            sample_indices, episode_sample, importance_weights = buffer.sample(
                                args.batch_size,
                                beta=replay_beta(args, runner.t_env),
                            )
                        else:
                            episode_sample = buffer.sample(args.batch_size)

                        # In the case of EOI, train the explorer.
                        explorer_hooks.before_learning(episode_sample)

                        # Truncate batch to only filled timesteps
                        # Retain the final filled observation used for bootstrapping, but discard
                        # unused padding after the longest episode in this sampled batch.
                        max_ep_t = episode_sample.max_t_filled()
                        episode_sample = episode_sample[:, :max_ep_t]

                        if episode_sample.device != args.device:
                            to_cuda(episode_sample, args.device)

                        # Learner training
                        train_kwargs = {}
                        # In the case of EMC, pass its episodic memory to the learner.
                        if args.name == "emc":
                            train_kwargs["ec_buffer"] = ec_buffer
                        if args.prioritized_buffer:
                            train_kwargs["per_weights"] = importance_weights
                        # The normal learner API is retained. Optional keyword arguments supply
                        # algorithm-specific memory or episode-level importance weights.
                        # PyMARL passes the training episode count at collection start.
                        # Every replay draw here sees the same number. Only the learner's
                        # own update count advances within this loop.
                        priorities = learner.train(
                            episode_sample,
                            runner.t_env,
                            episode,
                            **train_kwargs,
                        )
                        if args.prioritized_buffer:
                            buffer.update_priority(sample_indices, priorities)

                        # The policy update and any priority writes are complete. The
                        # trimmed view can keep the full image batch alive, so release
                        # it before ICES draws its own replay batches for the world models.
                        del episode_sample
                        explorer_hooks.after_learning(buffer, runner.t_env)

                        if args.learner in ON_POLICY_LEARNERS and not direct:
                            # Accumulate as many collections as needed for one update, then
                            # discard every episode from the old policy, including unsampled rows.
                            buffer.clear()

            # Release the last collection before evaluation or the next rollout.
            # Keeping it here overlaps training and evaluation image storage.
            del episode_batch
            runner.batch = None

            # ----------------- End Replay sampling and learner/explorer updates ----------------- #

            # A complete collection can overshoot the budget. Combine each periodic
            # trigger with this boundary so an aligned final step runs it only once.
            final_collection = runner.t_env >= args.t_max

            # -------------------------- Periodic and final evaluation --------------------------- #
            # Evaluate the updated policy without advancing the training interaction count.
            if evaluation.due(runner.t_env) or final_collection:
                logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
                logger.console_logger.info(
                    "Estimated time left: {}. Time passed: {}".format(
                        time_left(last_time, last_progress_step, runner.t_env, args.t_max),
                        time_str(time.time() - start_time),
                    )
                )
                last_time = time.time()
                last_progress_step = runner.t_env
                evaluation.run(runner.t_env)

            # ------------------------ End Periodic and final evaluation ------------------------- #

            # Finish reporting before taking the snapshot. When a summary and a
            # save coincide, a restart must measure both intervals from this step.
            episode += args.batch_size_run
            if runner.t_env - progress.last_summary >= args.log_interval or final_collection:
                logger.log_stat("episode", episode, runner.t_env)
                logger.print_recent_stats()
                progress.last_summary = runner.t_env

            # -------------------------------- Checkpoint saving --------------------------------- #
            if args.save_model and (
                progress.last_save is None
                or runner.t_env - progress.last_save >= args.save_model_interval
                or final_collection
            ):
                from pymarlzooplus.utils.learning.checkpoint_utils import checkpoint_directory

                save_path = os.path.join(args.results_path, "models", str(runner.t_env))
                logger.console_logger.info("Saving models to {}".format(save_path))
                with checkpoint_directory(save_path) as staging:
                    learner.save_models(staging)
                    # Resume at the next collection with the same target-update schedule.
                    counter = os.path.join(staging, "episodes.txt")
                    with open(counter, "w", encoding="ascii") as saved:
                        saved.write(str(episode))
                    if has_explorer:
                        explorer.save_models(staging)
                    if args.save_replay_buffer:
                        from pymarlzooplus.components.buffers import replay_checkpoint

                        logger.save_console_history(progress.console)
                        replay_checkpoint.save_replay_buffer(
                            staging,
                            buffer,
                            args,
                            ec_buffer,
                            runner=runner,
                            evaluation=evaluation,
                            progress=progress,
                        )
                    if args.wandb["enable"]:
                        logger.save_wandb_checkpoint(staging, runner.t_env)
                progress.last_save = runner.t_env

            # ------------------------------ End Checkpoint saving ------------------------------- #

        # ---------------------------------- End Training loop ----------------------------------- #

        # Record one final duration through the shared logger before cleanup or plotting.
        training_time_seconds = time.perf_counter() - training_start_time
        logger.log_stat("training_time_seconds", training_time_seconds, runner.t_env)
        logger.console_logger.info("Training time: {}".format(time_str(training_time_seconds)))
        logger.console_logger.info("Finished Training")
    finally:
        # A failed setup or interrupted rollout still owns its environments.
        # Release every evaluation group before the training encoder and workers.
        try:
            evaluation_cleanup.close()
        finally:
            try:
                if buffer is not None:
                    buffer.close()
            finally:
                runner.close_env()


def resolve_devices(config: Dict[str, Any], logger: logging.Logger) -> None:
    """Resolve image encoder sharing and device placement before Sacred records a run.

    Args:
        config: Merged settings with learner, CNN and optional image encoder flags.
        logger: Receives a warning for each setting that must change.

    Returns:
        None. Updates the effective settings in place. Repeating the check at
        the training boundary leaves already resolved settings unchanged.

    Raises:
        ValueError: A device flag, image mode or frozen encoder batch limit is invalid.
    """
    validate_device_flags(config)
    env_args = config["env_args"]
    # Decide whether a frozen encoder is actually shared before applying the
    # Windows restriction on passing CUDA tensors to spawned workers.
    resolve_image_encoding(env_args, config["batch_size_run"], logger)
    available = th.cuda.is_available()
    for flag in ("use_cuda", "use_cuda_cnn_modules"):
        if config[flag] and not available:
            config[flag] = False
            logger.warning("Setting %s=False because CUDA is unavailable.", flag)
    if config["use_cuda"] and not config["use_cuda_cnn_modules"]:
        config["use_cuda_cnn_modules"] = True
        logger.warning("Setting use_cuda_cnn_modules=True for a CUDA learner.")

    # A shared Windows encoder cannot hand CUDA storage to spawned workers.
    if env_args.get("image_encoder_use_cuda"):
        shared_windows = (
            sys.platform == "win32"
            and config["runner"] == "parallel"
            and config["batch_size_run"] > 1
            and env_args["centralized_image_encoding"]
        )
        if not available or shared_windows:
            env_args["image_encoder_use_cuda"] = False
            reason = "CUDA is unavailable" if not available else "the Windows encoder is shared"
            logger.warning("Setting image_encoder_use_cuda=False because %s.", reason)


def args_sanity_check(config: Dict[str, Any], _log: logging.Logger) -> Dict[str, Any]:
    """Adjust unavailable devices and collection-dependent settings in place.

    Resolve encoder sharing, device choices and the evaluation episode count
    for callers that start training without Sacred.

    Args:
        config (Dict[str, Any]): Named configuration values passed to the selected
            component; supported keys depend on that component.
        _log (logging.Logger): Sacred-provided standard logger for this experiment
            invocation.

    Returns:
        Dict[str, Any]: Named configuration values passed to the selected component;
            supported keys depend on that component.

    Raises:
        ValueError: The episode count, collection size, device or image settings are invalid.
    """
    from pymarlzooplus.utils.runtime.evaluation import resolve_evaluation_episodes

    # Direct callers of run() bypass Sacred's hook. Both resolvers are
    # idempotent when the public entry point already applied them.
    resolve_evaluation_episodes(config, _log)
    resolve_devices(config, _log)
    return config
