"""Training-loop glue for the Stable-Baselines3-backed policies.

SB3 algorithms own their own training loop (``model.learn(total_timesteps)``),
so instead of the framework's per-step ``update`` path they are driven here.
``run_sb3_loop`` wraps the game's :class:`~framework.base_env.BaseGameEnv`
(Gymnasium-compatible) for SB3, runs ``learn``, records one
:class:`~framework.analytics.GreedySimResult` per completed episode via a
callback, and returns a :class:`~framework.training.GreedyLoopResult` so the
standard analytics path works unchanged.

The heavy SB3 imports live inside the functions, so importing this module is
cheap — it is only imported when a ``LOOP_TYPE == "sb3"`` policy actually runs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import signal
import threading
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from framework.discard import discard_sb3_leftovers
from framework.fsio import atomic_path, replace
from framework.run_budget import RunBudget, read_progress

logger = logging.getLogger(__name__)


def _atomic_save(save_fn: Callable[[str], None], final_path: str) -> None:
    """Call ``save_fn(tmp_path)`` then atomically replace *final_path*.

    SB3's ``save`` / ``save_replay_buffer`` write directly to the given path;
    an interruption mid-write would corrupt it and break resume. Writing to a
    ``.tmp`` sibling first and swapping it in with ``os.replace`` (atomic on
    POSIX and Windows) means the previous checkpoint stays valid until the new
    one is fully written. (SB3's ``open_path`` only force-appends its own
    suffix when the given path has *no* suffix at all, so the ``.tmp``-suffixed
    path is never mangled.)
    """
    tmp_path = f"{final_path}.tmp"
    try:
        save_fn(tmp_path)
        replace(tmp_path, final_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


class NormalizeObsWrapper(gym.ObservationWrapper):
    """Divide raw observations by ``ObsSpec.scales`` before they reach SB3.

    The numpy-native policies (``WeightedLinearPolicy`` and friends) each
    divide by ``obs_spec.scales`` internally before using an observation —
    see ``framework/policies.py``. SB3 policies bypassed that convention
    entirely, training directly on raw env output. For games whose raw
    features span wildly different magnitudes (e.g. CarRacing's wheel
    angular velocity growing into the hundreds alongside a steer/gas/brake
    triplet in [-1, 1]), that starves the actor/critic networks of a usable
    gradient signal and shows up as a flat or noisy, non-converging reward
    curve that looks like a training bug rather than a scaling one.
    """

    def __init__(self, env: gym.Env, scales: np.ndarray) -> None:
        super().__init__(env)
        self._scales = np.asarray(scales, dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.asarray(observation, dtype=np.float32) / self._scales


class DiscretizeActionWrapper(gym.Wrapper):
    """Expose a ``Discrete(n)`` action space over a fixed table of actions.

    DQN-family algorithms (QR-DQN) need a discrete action space, but the games
    expose a continuous ``Box``.  This maps a discrete index to the matching row
    of ``discrete_actions`` (the same table the tabular policies use) before
    forwarding to the wrapped env.
    """

    def __init__(self, env: gym.Env, discrete_actions: np.ndarray) -> None:
        super().__init__(env)
        self._actions = np.asarray(discrete_actions, dtype=np.float32)
        if self._actions.ndim != 2 or len(self._actions) == 0:
            raise ValueError("DiscretizeActionWrapper requires a non-empty 2-D discrete_actions table.")
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def step(self, action):
        idx = int(np.asarray(action).reshape(-1)[0])
        return self.env.step(self._actions[idx])


def wrap_env_for_sb3(env: gym.Env, policy: Any, obs_spec: Any) -> gym.Env:
    """Apply the observation / action wrappers an SB3 *policy* is trained under."""
    if obs_spec is not None:
        env = NormalizeObsWrapper(env, obs_spec.scales)
    if getattr(policy, "REQUIRES_DISCRETE", False):
        if policy._discrete_actions is None:
            raise ValueError(f"policy_type={policy.POLICY_TYPE!r} needs a discrete action table but none was provided.")
        env = DiscretizeActionWrapper(env, policy._discrete_actions)
    return env


def _save_checkpoint(
    model, *, weights_file: str, off_policy: bool, after_model: Callable[[], None] | None = None
) -> None:
    """Persist the latest training state (model + replay buffer) for crash recovery.

    Distinct from the best-reward snapshot: this is overwritten on every
    checkpoint tick regardless of episode reward, so a resume picks up the
    actual training state as of the last checkpoint rather than a possibly
    stale best-episode snapshot.

    Resume counts from the model file, so *after_model* (the progress record)
    runs as soon as it is in place; the buffer carries its own step, so a save
    cut short before it is recognised on load.
    """
    from framework.sb3_policies import _checkpoint_zip_path, _replay_buffer_path

    _atomic_save(model.save, _checkpoint_zip_path(weights_file))
    if after_model is not None:
        after_model()
    if off_policy:
        model.replay_buffer.saved_at_timesteps = int(model.num_timesteps)
        _atomic_save(model.save_replay_buffer, _replay_buffer_path(weights_file))


class _StopRequest:
    """While entered, SIGINT/SIGTERM set a flag instead of unwinding the run.

    The training callback polls the flag, so ``learn`` returns between two env
    steps (never inside a gradient update) and the state can be saved.

    Under a run budget further signals are ignored until the block is left: a
    service manager or container stop signals the harness and the trainer alike,
    and the harness's own signal must not cut the save short (it kills the
    trainer itself after its stop wait).  Without one, a second signal raises
    ``KeyboardInterrupt`` and gives up on saving.

    A signal that was ignored on entry (a background job's SIGINT) stays ignored
    unless under a run budget, where the harness sends it on purpose.  Only the
    main thread can set handlers; elsewhere this does nothing.
    """

    def __init__(self, *, under_budget: bool = False) -> None:
        self.requested: str | None = None
        self._under_budget = under_budget
        self._old: dict[int, Any] = {}

    def _handle(self, signum, _frame) -> None:
        if self.requested is not None:
            if self._under_budget:
                return
            raise KeyboardInterrupt
        # No logging here: the signal may have arrived inside a log write.
        self.requested = signal.Signals(signum).name

    def __enter__(self) -> _StopRequest:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                if signal.getsignal(sig) != signal.SIG_IGN or self._under_budget:
                    self._old[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc) -> None:
        for sig, handler in self._old.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)
        self._old.clear()


def _write_best_record(weights_file: str, reward: float | None, *, keep: bool = False) -> None:
    """*reward* None: the model has no episode score.  *keep*: nor may it be replaced."""
    from framework.sb3_policies import _best_record_path

    with atomic_path(_best_record_path(weights_file)) as tmp, open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"best_reward": reward, "keep": keep}, fh)


def _drop_best_record(weights_file: str) -> None:
    from framework.sb3_policies import _best_record_path

    with contextlib.suppress(FileNotFoundError):
        os.remove(_best_record_path(weights_file))


def _score_from_history(model: Any, best_path: str, *, from_checkpoint: bool) -> tuple[bool, float | None]:
    """``(known, reward)`` of the model in *best_path*, read from *model*'s episode history.

    The best model is saved as its episode ends, before SB3 adds that episode to
    ``ep_info_buffer``: in a later model's buffer it is the entry that follows
    the best model's last one.  ``(True, None)`` means it provably has no score:
    no episode had finished when the checkpoint was written, nor at the best
    model, which is no later.  ``(False, None)``: the history cannot say.
    """
    from stable_baselines3.common.save_util import load_from_zip_file

    try:
        history = list(model.ep_info_buffer or [])
        data = load_from_zip_file(best_path, device="cpu")[0]
        before = list(data["ep_info_buffer"])
        if before:
            following = history.index(before[-1]) + 1
        elif not history:
            return from_checkpoint and data["num_timesteps"] <= model.num_timesteps, None
        elif len(history) < model.ep_info_buffer.maxlen:  # the very first episode
            following = 0
        else:
            return False, None
        return True, float(history[following]["r"])
    except Exception as exc:  # an unreadable file or unexpected contents: the score is unknown
        logger.debug("[sb3] cannot tell what %s scored: %r", best_path, exc)
        return False, None


def _void_best(weights_file: str, progress_path: str) -> None:
    """Forget every recorded score of a best-reward model that is no longer there."""
    _drop_best_record(weights_file)
    record = read_progress(progress_path)
    if record.get("best_reward") is not None:
        with atomic_path(progress_path) as tmp, open(tmp, "w", encoding="utf-8") as fh:
            json.dump({**record, "best_reward": None}, fh)


def _resume_best(model: Any, weights_file: str, budget: RunBudget) -> tuple[float, bool]:
    """``(reward to beat, keep)`` for the best-reward model of a resumed run.

    *keep*: its score cannot be established, so it is not to be replaced.

    A resume must not replace ``*_sb3_model.zip`` with a worse model.  **The rule,
    with and without a run budget: the reward to beat is the highest score that any
    of three sources gives.**  A belief that is too high only delays saving a new
    best, and moving the model away clears it; one that is too low destroys a model.
    Any of the three can be too low, so none may override a higher one:

    * ``<stem>_sb3_best.json``, written by runs without a budget: left behind when a
      later run (under a budget, killed before it removed the file, or by a version
      that did not know it) saves a better model;
    * the episode history of the resumed model (:func:`_score_from_history`): after
      a kill between saving a best model and the next checkpoint, the episode in
      that place is a different one, played by the resumed run;
    * run_progress.json: a run without a budget does not update it.

    If no source gives a number but one says the model has no score, the next
    episode replaces it.  If none says anything, the file is kept, and a
    ``keep`` record makes that stick: a later history could name the wrong episode.

    Without a best-model file there is nothing to protect: every record is voided.
    """
    from framework.sb3_policies import _best_record_path, _checkpoint_zip_path, _model_zip_path

    best_path = _model_zip_path(weights_file)
    record_path = _best_record_path(weights_file)
    progress_path = os.path.join(os.path.dirname(os.path.abspath(weights_file)), "run_progress.json")
    if not os.path.exists(best_path):
        logger.info("[sb3] no best-reward model at %s: the next finished episode becomes the best", best_path)
        _void_best(weights_file, progress_path)
        return -math.inf, False

    has_record = os.path.exists(record_path)
    record = read_progress(record_path) if has_record else {}
    # An unreadable record counts as "keep": it may have held a high score.
    keep = has_record and record.get("best_reward") is None and record.get("keep") is not False
    scores: dict[str, float] = {}
    if not keep:
        known, from_history = _score_from_history(
            model, best_path, from_checkpoint=os.path.exists(_checkpoint_zip_path(weights_file))
        )
        if budget.active:
            progress = bool(budget.done or budget.episodes or math.isfinite(budget.best_reward))
            recorded = budget.best_reward if math.isfinite(budget.best_reward) else None
        else:
            progress = os.path.exists(progress_path)
            recorded = read_progress(progress_path).get("best_reward")
        found = {record_path: record.get("best_reward"), "the checkpoint's episode history": from_history}
        found[progress_path] = recorded
        scores = {source: float(score) for source, score in found.items() if score is not None}
        keep = not (scores or has_record or known or progress)
    source = max(scores, key=lambda name: scores[name]) if scores else None
    reward = None if source is None else scores[source]
    # Under a run budget the progress record carries a score from here on.
    if keep or not budget.active:
        _write_best_record(weights_file, reward, keep=keep)
    if keep:
        logger.warning(
            "[sb3] keeping %s as it is: nothing records what it scored, so no episode can be shown to be better. "
            "This and later resumes do not write it; move it elsewhere and the next finished episode of a later "
            "run is saved as the best model. The latest model is still saved to the checkpoint.",
            best_path,
        )
    elif reward is not None:
        logger.info("[sb3] best reward so far %+.1f (from %s): only a better episode replaces it", reward, source)
    return -math.inf if reward is None else reward, keep


def _leave_leftovers_behind(weights_file: str, budget: RunBudget) -> None:
    """A run that starts without a model inherits nothing: see :func:`discard_sb3_leftovers`."""
    progress_path = os.path.join(os.path.dirname(os.path.abspath(weights_file)), "run_progress.json")
    # The budget may count from another file (a grid's): only its own record is forgotten.
    own_record = budget.progress_file is not None and os.path.realpath(budget.progress_file) == os.path.realpath(
        progress_path
    )
    moved = discard_sb3_leftovers(weights_file)
    if moved is None:
        return
    if own_record and os.path.exists(os.path.join(moved, "run_progress.json")):
        budget.forget()
    logger.warning(
        "[sb3] starting without a model: %s of an earlier run moved to %s",
        ", ".join(sorted(os.listdir(moved))),
        moved,
    )


# Cap on the per-episode trajectories an SB3 run keeps in memory.
_MAX_SB3_TRACES = 400
_SB3_TRACE_SAMPLE_EVERY = 2  # record position every N steps, as framework.training does


@dataclasses.dataclass
class _Buffer:
    """One env's samples of the episode in flight."""

    steps: int = 0
    xs: list = dataclasses.field(default_factory=list)
    zs: list = dataclasses.field(default_factory=list)
    speeds: list = dataclasses.field(default_factory=list)
    times: list = dataclasses.field(default_factory=list)
    inputs: list = dataclasses.field(default_factory=list)
    throttle_counts: list = dataclasses.field(default_factory=lambda: [0, 0, 0])  # brake, coast, accel


class _TraceSampler:
    """Keep an evenly thinned, bounded sample of episode trajectories.

    Samples are buffered per env and cleared at each episode end.  Every
    ``stride``-th episode (and every new best) keeps a ``RunTrace``; once more
    than ``_MAX_SB3_TRACES`` are held, the stride doubles and the others are
    dropped, so memory does not grow with run length.  Where the env reports
    race times (``info["race_time_ms"]``), the first finished and the fastest
    lap also keep theirs.
    """

    def __init__(self) -> None:
        self._buffers: dict[int, _Buffer] = {}
        self._kept: list[tuple[int, Any]] = []  # (index into greedy_sims, sim)
        self._first_lap: Any = None
        self._best_lap: Any = None
        self.stride = 1

    def step(self, env_idx: int, info: dict) -> None:
        if "pos_x" not in info:
            return
        buf = self._buffers.setdefault(env_idx, _Buffer())
        buf.steps += 1
        inputs = info.get("applied_inputs")  # (accel, brake, steer) as the game got them
        if inputs is not None:
            buf.throttle_counts[2 if inputs[0] >= 0.5 else 0 if inputs[1] >= 0.5 else 1] += 1
        if buf.steps % _SB3_TRACE_SAMPLE_EVERY == 0:
            buf.xs.append(float(info["pos_x"]))
            buf.zs.append(float(info.get("pos_z", 0.0)))
            if "speed_ms" in info:
                buf.speeds.append(float(info["speed_ms"]))
            if "race_time_ms" in info:
                buf.times.append(int(info["race_time_ms"]))
            if inputs is not None:
                buf.inputs.append(tuple(inputs))

    def finish(self, env_idx: int, sim: Any, info: dict, best: Any) -> None:
        """Attach the buffered trajectory to *sim* if sampled; reset the buffer."""
        from framework.analytics import RunTrace

        buf = self._buffers.pop(env_idx, None) or _Buffer()
        sim.throttle_counts = buf.throttle_counts
        new_lap = bool(buf.times) and sim.finish_time_s is not None
        first_lap = new_lap and self._first_lap is None
        best_lap = new_lap and (self._best_lap is None or sim.finish_time_s < self._best_lap.finish_time_s)
        if not buf.xs or not (sim.improved or sim.sim % self.stride == 0 or first_lap or best_lap):
            return
        sim.trace = RunTrace(
            pos_x=buf.xs,
            pos_z=buf.zs,
            throttle_state=buf.inputs,
            total_reward=sim.reward,
            track_progress=sim.final_track_progress,
            finished=sim.finish_time_s is not None or sim.laps_completed > 0 or bool(info.get("finished")),
            speed_trace=buf.speeds,
            time_ms=buf.times,
            throttle_every=_SB3_TRACE_SAMPLE_EVERY if buf.inputs else 1,
        )
        if first_lap:
            self._first_lap = sim
        if best_lap:
            self._best_lap = sim
        self._kept.append((sim.sim, sim))
        # The lap traces are held on top of the cap, so that thinning always ends.
        while sum(s is not self._first_lap and s is not self._best_lap for _, s in self._kept) > _MAX_SB3_TRACES:
            self.stride *= 2
            kept = []
            for index, other in self._kept:
                if (
                    index % self.stride == 0
                    or other is best
                    or other is self._first_lap
                    or other is self._best_lap
                    or (other is sim and sim.improved)
                ):
                    kept.append((index, other))
                else:
                    other.trace = None
            self._kept = kept


def _make_sim_recorder(
    greedy_sims: list,
    *,
    weights_file: str,
    patience: int,
    checkpoint_freq: int,
    off_policy: bool,
    budget: RunBudget | None = None,
    target_timesteps: int = 0,
    stop: _StopRequest | None = None,
    best_so_far: float | None = None,
    keep_best: bool = False,
):
    """Build an SB3 callback that records per-episode telemetry, saves the best
    model, and periodically checkpoints the full training state for resume."""
    from stable_baselines3.common.callbacks import BaseCallback

    from framework.analytics import GreedySimResult, compute_canonical_score
    from framework.sb3_policies import _model_zip_path
    from framework.training import (
        _episode_metrics_suffix,
        _finish_time_from_info,
        _game_extras_from_info,
        _task_outcome,
    )

    best_path = _model_zip_path(weights_file)
    chunk = budget or RunBudget()
    first_sim = chunk.episodes

    class _SimRecorder(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            # In keep mode the file's score is unknown: this run counts its own, and writes no best model.
            self.best_reward = chunk.best_reward if best_so_far is None or keep_best else best_so_far
            self.best_sim: int | None = None
            self.sims_since_improve = 0
            self.early_stopped = False
            self.early_stop_sim: int | None = None
            self._last_checkpoint_step = 0
            self._traces = _TraceSampler()
            self._best_result: GreedySimResult | None = None

        def _on_training_start(self) -> None:
            # On resume, num_timesteps already reflects steps from prior
            # invocations; anchor the cadence to that so the first _on_step
            # doesn't immediately re-checkpoint (num_timesteps - 0 would
            # already exceed checkpoint_freq).
            self._last_checkpoint_step = self.num_timesteps

        def _on_step(self) -> bool:
            if checkpoint_freq > 0 and self.num_timesteps - self._last_checkpoint_step >= checkpoint_freq:
                _save_checkpoint(
                    self.model, weights_file=weights_file, off_policy=off_policy, after_model=lambda: _record(self)
                )
                self._last_checkpoint_step = self.num_timesteps
                logger.debug("[sb3] checkpoint saved at %d timesteps", self.num_timesteps)
            for env_idx, info in enumerate(self.locals.get("infos", [])):
                if not isinstance(info, dict):
                    continue
                self._traces.step(env_idx, info)
                ep = info.get("episode")
                if ep is None:
                    continue
                sim_idx = first_sim + len(greedy_sims)
                reward = float(ep["r"])
                total_steps = int(ep["l"])
                improved = reward > self.best_reward
                if improved:
                    self.best_reward = reward
                    self.best_sim = sim_idx
                    self.sims_since_improve = 0
                    if not keep_best:

                        def _model_then_score(tmp: str, score: float = reward) -> None:
                            # Serialise, write the score, and only then is the model renamed into place:
                            # cut short, the record can only ask for too much.
                            self.model.save(tmp)
                            if chunk.active:
                                # Score only: iterations_done still names the last checkpoint.
                                chunk.best_reward = score
                                chunk.flush()
                            else:
                                _write_best_record(weights_file, score)

                        _atomic_save(_model_then_score, best_path)
                        if chunk.active:
                            _drop_best_record(weights_file)
                else:
                    self.sims_since_improve += 1
                progress = info.get("track_progress")
                finish_time = _finish_time_from_info(info)
                lateral = info.get("mean_abs_lateral_offset")
                greedy_sims.append(
                    GreedySimResult(
                        sim=sim_idx,
                        reward=reward,
                        improved=improved,
                        throttle_counts=[0, 0, 0],
                        total_steps=total_steps,
                        termination_reason=info.get("termination_reason"),
                        final_track_progress=float(progress or 0.0),
                        laps_completed=int(info.get("laps_completed", 0)),
                        finish_time_s=None if finish_time is None else float(finish_time),
                        mean_abs_lateral_offset=None if lateral is None else float(lateral),
                        reward_components=info.get("episode_reward_components"),
                        canonical_score=None
                        if progress is None
                        else float(compute_canonical_score(*_task_outcome(info), lateral or 0.0)),
                        # Terminal-step info carries the env's episode_* scalars
                        # (Monitor passes it through); bulk series only when improved.
                        game_extras=_game_extras_from_info(info, improved),
                    )
                )
                if improved:
                    self._best_result = greedy_sims[-1]
                self._traces.finish(env_idx, greedy_sims[-1], info, self._best_result)
                chunk.note_step(self.num_timesteps)
                logger.info(
                    "ep %d  r=%+.1f  steps=%d%s%s",
                    sim_idx,
                    reward,
                    total_steps,
                    _episode_metrics_suffix(info),
                    "  *best*" if improved else "",
                )
                if patience > 0 and self.sims_since_improve >= patience:
                    self.early_stopped = True
                    self.early_stop_sim = sim_idx
                    logger.info("[sb3] early stop at ep %d (no improvement for %d eps)", sim_idx, patience)
                    return False
            if stop is not None and stop.requested:
                logger.warning(
                    "[sb3] %s received: stopping at %d timesteps to save", stop.requested, self.num_timesteps
                )
                return False
            return not chunk.exhausted(self.num_timesteps)

    def _record(recorder) -> None:
        # Written right after the checkpoint's model, so the two always describe the same state.
        chunk.done, chunk.target = recorder.num_timesteps, target_timesteps
        chunk.episodes = first_sim + len(greedy_sims)
        chunk.best_reward = recorder.best_reward
        chunk.flush()

    return _SimRecorder()


def run_sb3_loop(
    *,
    env,
    policy,
    n_sims: int,
    weights_file: str,
    training_params: dict,
    obs_spec: Any = None,
    patience: int = 0,
    warmup_action: Any = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
    log_stats_every_n_sims: int = 0,
    budget: RunBudget | None = None,
    before_training: Callable[[], None] | None = None,
):
    """Drive an SB3-backed policy and return a GreedyLoopResult.

    ``warmup_action`` / ``live_monitor`` are accepted for dispatch parity but
    not applied — SB3 owns the rollout loop, so the framework's forced-warmup
    and live-monitor hooks do not participate in an SB3 run.
    """
    from stable_baselines3.common.monitor import Monitor

    from framework.sb3_policies import _model_zip_path
    from framework.training import GreedyLoopResult

    if warmup_action is not None and warmup_steps > 0:
        logger.info("[sb3] warmup (action forcing) is not applied under the SB3 loop; ignoring.")

    wrapped = Monitor(wrap_env_for_sb3(env, policy, obs_spec))

    budget = budget or RunBudget()
    target_timesteps = policy.total_timesteps(n_sims)
    off_policy = getattr(policy, "OFF_POLICY", False)
    with _StopRequest(under_budget=budget.active) as stop:
        model = policy.build_model(wrapped)
        resumed = bool(getattr(policy, "_resume", False))
        already_done = int(model.num_timesteps) if resumed else 0
        remaining_timesteps = max(0, target_timesteps - already_done)
        if resumed:
            logger.info(
                "[sb3] %s — resuming at %d/%d timesteps (%d remaining, algo=%s)",
                policy.POLICY_TYPE,
                already_done,
                target_timesteps,
                remaining_timesteps,
                policy.SB3_ALGO,
            )
        else:
            logger.info(
                "[sb3] %s — training for %d timesteps (algo=%s)", policy.POLICY_TYPE, target_timesteps, policy.SB3_ALGO
            )

        # Before the progress record is brought up to date below: an empty one still reads as empty.
        best_so_far, keep_best = _resume_best(model, weights_file, budget) if resumed else (None, False)
        if best_so_far is not None and not keep_best:
            budget.best_reward = best_so_far

        if resumed and budget.active and budget.done != already_done:
            logger.warning(
                "[sb3] the progress record says step %d but the model is at %d; continuing from %d",
                budget.done,
                already_done,
                already_done,
            )
            budget.done, budget.target = already_done, target_timesteps
            budget.flush()

        if before_training is not None:
            before_training()  # the model is built: nothing below can refuse the run
        if not resumed and not stop.requested:
            _leave_leftovers_behind(weights_file, budget)

        greedy_sims: list = []
        first_episode = budget.episodes
        checkpoint_freq = int(policy._params.get("checkpoint_freq", 10_000))
        recorder = _make_sim_recorder(
            greedy_sims,
            weights_file=weights_file,
            patience=patience,
            checkpoint_freq=checkpoint_freq,
            off_policy=off_policy,
            budget=budget,
            target_timesteps=target_timesteps,
            stop=stop,
            best_so_far=best_so_far,
            keep_best=keep_best,
        )

        if remaining_timesteps > 0 and not budget.exhausted(already_done) and not stop.requested:
            model.learn(
                total_timesteps=remaining_timesteps,
                callback=recorder,
                progress_bar=False,
                reset_num_timesteps=not resumed,
            )
        elif remaining_timesteps <= 0:
            logger.info("[sb3] already at or past target total_timesteps=%d; skipping training.", target_timesteps)
        policy.set_model(model)

        # Checkpoint the final training state so a subsequent resume picks up
        # exactly where this run left off, even if it ended cleanly or was stopped.
        # A stop before the first step leaves the files as they are: there is
        # nothing to add, and a fresh run must not be left with a step-0 checkpoint.
        untouched = stop.requested is not None and int(model.num_timesteps) == already_done

        def _record_final() -> None:
            if budget.active:
                budget.done, budget.target = int(model.num_timesteps), target_timesteps
                budget.episodes = first_episode + len(greedy_sims)
                budget.best_reward = max(budget.best_reward, recorder.best_reward)
                budget.flush()

        if untouched:
            _record_final()
        else:
            started = time.monotonic()
            _save_checkpoint(model, weights_file=weights_file, off_policy=off_policy, after_model=_record_final)
            logger.info(
                "[sb3] saved %s at %d timesteps (%.1f s)",
                "model, optimiser state and replay buffer" if off_policy else "model and optimiser state",
                int(model.num_timesteps),
                time.monotonic() - started,
            )

        # Persist YAML metadata; the callback already saved the best-scoring model
        # zip whenever an episode improved on it this invocation.
        import yaml

        with atomic_path(weights_file) as tmp, open(tmp, "w") as f:
            yaml.dump(policy.to_cfg(), f, default_flow_style=False, sort_keys=False)
        best_path = _model_zip_path(weights_file)
        if recorder.best_sim is None:
            # No episode completed this invocation (e.g. training was skipped
            # because the resumed run already hit its target, or the remaining
            # budget ended mid-episode). Only fall back to writing the current
            # model as the "best" snapshot if none exists yet — otherwise this
            # would clobber a genuine champion with the (not necessarily better)
            # checkpoint state the run resumed from.
            if not os.path.exists(best_path) and not untouched:
                _atomic_save(model.save, best_path)
                if budget.active:
                    _drop_best_record(weights_file)
                else:
                    _write_best_record(weights_file, None)
            best_reward = float("-inf") if not greedy_sims else max(s.reward for s in greedy_sims)
        else:
            best_reward = recorder.best_reward

    if stop.requested and not budget.active:
        # Saved; now let Ctrl+C end the process (e.g. the rest of a grid search).
        # Under a run budget, return so the chunk's results are written too.
        raise KeyboardInterrupt

    return GreedyLoopResult(
        policy=policy,
        best_reward=best_reward,
        greedy_sims=greedy_sims,
        early_stopped=recorder.early_stopped,
        early_stop_sim=recorder.early_stop_sim,
    )
