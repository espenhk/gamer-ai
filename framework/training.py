"""Game-agnostic RL training loop.

Entry point: train_rl()

All game-specific details are injected as parameters:
    make_env_fn     — zero-argument factory returning a BaseGameEnv
    probe_actions   — list of ProbeAction for the probe phase
    warmup_action   — forced action during episode warmup steps
    warmup_steps    — how many steps to force the warmup action

Policy construction is also parameterised so the loop never imports from games/.
"""

from __future__ import annotations

import datetime
import logging
import math
import os
import re
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from framework.analytics import (
    ColdStartRestartResult,
    ColdStartSimResult,
    ExperimentData,
    GreedySimResult,
    ProbeResult,
    RunTrace,
    compute_canonical_score,
    save_experiment_data_json,
)
from framework.discard import (
    check_movable,
    discard_saved_policy,
    discard_sb3_leftovers,
    orphaned_progress,
)
from framework.evaluate import check_training_seed
from framework.fsio import atomic_path
from framework.live_monitor import make_live_monitor
from framework.obs_fingerprint import (
    check_or_record_obs_fingerprint,
    obs_spec_as_trained,
    recorded_behaviours,
    starts_over,
)
from framework.obs_spec import ObsSpec
from framework.policies import (
    LINEAR_OUTPUT_KEYS,
    POLICY_REGISTRY,
    BasePolicy,
    GeneticPolicy,
    WeightedLinearPolicy,
)
from framework.policies import (
    trainer_state_path as _trainer_state_path_canonical,
)
from framework.run_budget import CHUNK_DATA_NAME, PROGRESS_ENV, RunBudget
from framework.run_config import GameSpec, ProbeAction, ProbeSpec, RunConfig, WarmupSpec
from framework.sim_retention import MAX_BULK_SIMS, SimRetention
from framework.version import code_version

logger = logging.getLogger(__name__)

_TRACE_SAMPLE_EVERY = 2  # record position every N steps
_stats_best: list[dict | None] = [None]  # mutable ref to best episode info for _log_periodic_stats


#: Largest weight snapshot kept in ``GreedySimResult.weights``, counted in numbers.
#: Every episode's record stays in memory and in ``experiment_data.json``, so a
#: larger network's weights are not kept per episode (the policy still saves its
#: champion).  The linear policies the weight-evolution plots read are well below.
MAX_SIM_WEIGHT_VALUES = 2_000


def _sim_weights(cfg: dict) -> dict | None:
    """*cfg* if it holds at most ``MAX_SIM_WEIGHT_VALUES`` numbers, else ``None``."""
    left = MAX_SIM_WEIGHT_VALUES
    stack: list = [cfg]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            if len(item) > left:  # stop before walking a large array
                return None
            stack.extend(item)
        elif isinstance(item, np.ndarray):
            left -= item.size
        elif isinstance(item, (int, float, np.number)):
            left -= 1
        if left < 0:
            return None
    return cfg


def _trainer_state_path(weights_file: str) -> str:
    return _trainer_state_path_canonical(weights_file)


def _mean_weights_path(weights_file: str) -> str:
    """``policy_weights.yaml`` -> ``policy_weights_mean.yaml``, beside it."""
    root, ext = os.path.splitext(weights_file)
    return f"{root}_mean{ext}"


# ---------------------------------------------------------------------------
# Constant-action policy (probe phase)
# ---------------------------------------------------------------------------


class _ConstantPolicy:
    """Always returns the same action — used during cold-start probing."""

    def __init__(self, action: np.ndarray) -> None:
        self._action = action

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self._action

    def update(self, *_, **__) -> None:
        pass

    def on_episode_start(self, **kwargs) -> None:
        pass


# ---------------------------------------------------------------------------
# Policy factory
# ---------------------------------------------------------------------------


def _resolve_policy_class(policy_type: str) -> type[BasePolicy]:
    """Look up *policy_type* in POLICY_REGISTRY, raising if unknown."""
    cls = POLICY_REGISTRY.get(policy_type)
    if cls is None:
        raise ValueError(f"Unknown policy_type: {policy_type!r}. Registered: {sorted(POLICY_REGISTRY)}")
    return cls


def _assert_policy_compatible(
    cls: type[BasePolicy],
    policy_type: str,
    game_name: str,
) -> None:
    """Raise ValueError if *cls* declares itself incompatible with *game_name*."""
    ok, hint = cls.compatible_with(game_name)
    if not ok:
        msg = f"policy_type={policy_type!r} is not compatible with game={game_name!r}."
        if hint:
            msg += f" {hint}"
        raise ValueError(msg)


def _make_policy(
    policy_type: str,
    *,
    obs_spec: ObsSpec,
    head_names: list[str],
    discrete_actions: np.ndarray,
    weights_file: str,
    policy_params: dict,
    re_initialize: bool,
    game_name: str = "",
) -> BasePolicy:
    """Construct a policy via POLICY_REGISTRY, after a game-compatibility check."""
    cls = _resolve_policy_class(policy_type)
    _assert_policy_compatible(cls, policy_type, game_name)
    return cls.make(
        obs_spec=obs_spec,
        head_names=head_names,
        discrete_actions=discrete_actions,
        weights_file=weights_file,
        policy_params=policy_params,
        re_initialize=re_initialize,
    )


# ---------------------------------------------------------------------------
# Single episode
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dataclass


@_dataclass
class EpisodeResult:
    """Result of a single training episode returned by ``_run_episode``."""

    reward: float  # total accumulated reward for the episode
    info: dict  # final step info dict from env
    throttle_counts: list  # [brake_steps, coast_steps, accel_steps]
    total_steps: int  # number of env steps taken
    trace: RunTrace  # sampled trajectory


@_dataclass
class ProbePhaseResult:
    """Result of the cold-start probe phase returned by ``_run_probes``."""

    best_reward: float  # reward of the best probe action (at probe length)
    probe_results: list[ProbeResult]  # per-action probe results
    # Reward of the best probe action re-measured at the full episode length
    # (the length cold-start runs at), or None when the env has no adjustable
    # limit / the probe already ran at full length.  Use ``floor_reward``.
    full_length_reward: float | None = None

    @property
    def floor_reward(self) -> float:
        """Probe floor comparable with full-length cold-start rewards."""
        return self.best_reward if self.full_length_reward is None else self.full_length_reward


@_dataclass
class ColdStartPhaseResult:
    """Result of the cold-start search returned by ``_cold_start_search``."""

    policy: WeightedLinearPolicy  # best policy found
    best_reward: float  # reward achieved by best policy
    restart_results: list[ColdStartRestartResult]  # per-restart detail


@_dataclass
class EvaluatorBatch:
    """Per-generation scores returned by ``_evaluate_with_evaluator``."""

    rewards: list[float]  # per-individual mean reward (submission order)
    total_steps: int  # summed step count across all individuals
    info: dict  # info dict from the best-scoring individual
    trace: Any  # RunTrace | None from the best-scoring individual


@_dataclass
class GreedyLoopResult:
    """Combined output of any greedy / ES / CMA-ES / genetic training loop."""

    policy: Any  # trained policy (concrete type varies)
    best_reward: float  # best reward seen during training
    greedy_sims: list[GreedySimResult]  # per-sim telemetry
    early_stopped: bool  # True if patience triggered early stop
    early_stop_sim: int | None  # sim/gen index where early stop fired


def _run_episode(
    env,
    policy,
    obs: np.ndarray,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    reset_info: dict | None = None,
    live_monitor: Any = None,
) -> EpisodeResult:
    """Run one episode from *obs* until terminated/truncated.

    Parameters
    ----------
    reset_info :
        The info dict returned by ``env.reset()`` for this episode.
        Forwarded to ``policy.on_episode_start(info=reset_info)`` so
        that policies can prime state (e.g. available-actions masks)
        before the first ``policy(obs)`` call.  With a warm-up, the info
        of the last warm-up step is forwarded instead.

    Returns
    -------
    EpisodeResult
        Named result with fields: ``reward``, ``info``, ``throttle_counts``,
        ``total_steps``, and ``trace``.
    """
    total_reward = 0.0
    steps = 0
    info: dict = {}
    throttle_counts = [0, 0, 0]
    turning_steps = 0
    pos_x: list[float] = []
    pos_z: list[float] = []
    throttle_state: list = []
    speed_trace: list[float] = []
    time_ms: list[int] = []
    prev_obs = obs
    lateral_offset_sum = 0.0
    lateral_offset_steps = 0

    # Warm-up steps never reach the policy, so with a warm-up the episode starts
    # for it on the info of the last warm-up step (#593).
    has_warmup = warmup_action is not None and warmup_steps > 0
    if not has_warmup:
        policy.on_episode_start(info=reset_info or {})

    def _batch_obs(obs_arr: np.ndarray) -> bool:
        return isinstance(obs_arr, np.ndarray) and obs_arr.ndim == 2

    while True:
        in_warmup = (warmup_action is not None) and (steps < warmup_steps)
        if in_warmup:
            action = warmup_action
            if action is not None and _batch_obs(obs):
                action = np.repeat(
                    np.asarray(action, dtype=np.float32)[np.newaxis, :],
                    obs.shape[0],
                    axis=0,
                )
        else:
            if _batch_obs(obs):
                action = np.stack(
                    [np.asarray(policy(agent_obs), dtype=np.float32) for agent_obs in obs],
                    axis=0,
                )
            else:
                action = policy(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if in_warmup and (steps == warmup_steps or terminated or truncated):
            policy.on_episode_start(info=info)
        lo = info.get("lateral_offset")
        if lo is not None:
            lateral_offset_sum += abs(float(lo))
            lateral_offset_steps += 1
        if live_monitor is not None:
            live_monitor.on_step(next_obs, reward, info, action=action)

        if not in_warmup:
            if _batch_obs(prev_obs) and _batch_obs(next_obs):
                n_agents = min(prev_obs.shape[0], next_obs.shape[0], len(action))
                for i in range(n_agents):
                    policy.update(
                        prev_obs[i],
                        action[i],
                        reward,
                        next_obs[i],
                        terminated or truncated,
                        info=info,
                    )
            else:
                policy.update(
                    prev_obs,
                    action,
                    reward,
                    next_obs,
                    terminated or truncated,
                    info=info,
                )

        prev_obs = next_obs
        obs = next_obs

        # Throttle classification (works for any action with accel@[1], brake@[2])
        action_stats = action[0] if isinstance(action, np.ndarray) and action.ndim == 2 else action
        if len(action_stats) >= 3:
            accel_on = float(action_stats[1]) >= 0.5
            brake_on = float(action_stats[2]) >= 0.5
            if brake_on and not accel_on:
                t = 0
            elif accel_on:
                t = 2
            else:
                t = 1
            throttle_counts[t] += 1
            throttle_state.append((float(action_stats[1]), float(action_stats[2]), float(action_stats[0])))
            if abs(float(action_stats[0])) > 0.05:
                turning_steps += 1

        if steps % _TRACE_SAMPLE_EVERY == 0:
            pos_x.append(float(info.get("pos_x", 0.0)))
            pos_z.append(float(info.get("pos_z", 0.0)))
            if "speed_ms" in info:
                speed_trace.append(float(info["speed_ms"]))
            if "race_time_ms" in info:
                time_ms.append(int(info["race_time_ms"]))

        if terminated or truncated:
            _print_episode_summary(info, steps, total_reward, truncated)
            if len(action_stats) >= 3:
                _print_action_stats(throttle_counts, turning_steps, steps)
            break

    # Canonical score is only meaningful for games that report track_progress
    # (the racing-style games); leave it None for SC2/Atari/etc. so the
    # `is not None` no-op guards on the canonical plots/stats stay accurate.
    track_progress: float | None = None
    finished: bool | None = None
    mean_lateral_offset_m: float | None = None
    canonical_score: float | None = None
    if "track_progress" in info:
        track_progress = float(info["track_progress"])
        finished = _task_outcome(info)[1]
        # Prefer the per-step lateral_offset accumulated above (works for any
        # racing env that reports it); fall back to an env-precomputed
        # mean_abs_lateral_offset (as TMNF also surfaces on GreedySimResult)
        # if no per-step samples were collected.
        if lateral_offset_steps > 0:
            mean_lateral_offset_m = lateral_offset_sum / lateral_offset_steps
        else:
            mabs = info.get("mean_abs_lateral_offset")
            mean_lateral_offset_m = float(mabs) if mabs is not None else None
        canonical_score = compute_canonical_score(
            *_task_outcome(info),
            mean_lateral_offset_m if mean_lateral_offset_m is not None else 0.0,
        )

    trace = RunTrace(
        pos_x=pos_x,
        pos_z=pos_z,
        throttle_state=throttle_state,
        total_reward=total_reward,
        track_progress=track_progress,
        finished=finished,
        mean_lateral_offset_m=mean_lateral_offset_m,
        canonical_score=canonical_score,
        speed_trace=speed_trace,
        time_ms=time_ms,
    )
    return EpisodeResult(
        reward=total_reward,
        info=info,
        throttle_counts=throttle_counts,
        total_steps=steps,
        trace=trace,
    )


def _print_episode_summary(info: dict, steps: int, total_reward: float, truncated: bool) -> None:
    metrics = _episode_metrics_suffix(info)
    if metrics:
        logger.info("ep end  r=%+.1f  steps=%d%s", total_reward, steps, metrics)
    finished = bool(info.get("finished", False))
    outcome = "truncated" if truncated else ("finished" if finished else "terminated")
    skipped_frames = _episode_skipped_frames(info)
    skipped_suffix = f"  skipped_frames={skipped_frames}" if skipped_frames is not None else ""
    player_outcome = info.get("player_outcome")
    raw_reward = info.get("raw_reward")
    if player_outcome is not None or raw_reward is not None:
        if player_outcome is not None:
            outcome_v = float(player_outcome)
            if outcome_v > 0:
                outcome_s = "win"
            elif outcome_v < 0:
                outcome_s = "loss"
            else:
                outcome_s = "draw"
        else:
            outcome_s = str(info.get("termination_reason", outcome))
        reward_v = float(raw_reward if raw_reward is not None else 0.0)
        score = float(info.get("score", 0.0))
        logger.debug(
            "ep end  %s  r=%+.1f  steps=%d  outcome=%s  reward=%+.1f  score=%+.1f%s",
            outcome,
            total_reward,
            steps,
            outcome_s,
            reward_v,
            score,
            skipped_suffix,
        )
        return
    logger.debug("ep end  %s  r=%+.1f  steps=%d%s", outcome, total_reward, steps, skipped_suffix)


def _episode_metrics_suffix(info: dict) -> str:
    """Log-line text for a game's ``episode_metrics`` (``""`` when it reports none)."""
    metrics = dict(info.get("episode_metrics") or {})
    if not metrics:
        return ""
    if "episode_native_return" in info:
        metrics = {"native_return": info["episode_native_return"], **metrics}
    if info.get("finish_time_s") is not None:
        metrics["finish_time_s"] = info["finish_time_s"]
    return "".join(f"  {k}={v:.1f}" if isinstance(v, float) else f"  {k}={v}" for k, v in metrics.items())


def _episode_skipped_frames(info: dict) -> int | None:
    """Return non-negative episode skipped-frame count when present in info."""
    skipped = info.get("episode_skipped_frames")
    if skipped is None:
        return None
    try:
        return max(0, int(skipped))
    except (TypeError, ValueError):
        return None


def _finish_time_from_info(info: dict) -> float | None:
    """Finish time of an episode, from its terminal ``info``.

    Games whose episodes continue past a finish (TMNF laps) report their best
    lap in ``finish_time_s``; for the others a finish ends the episode.
    """
    if "finish_time_s" in info:
        return info["finish_time_s"]
    return info.get("elapsed_s") if info.get("finished") else None


def _task_outcome(info: dict) -> tuple[float, bool]:
    """``(progress, finished)`` for the canonical score; a completed lap counts."""
    if info.get("laps_completed", 0) > 0:
        return 1.0, True
    return float(info.get("track_progress", 0.0)), bool(info.get("finished", False))


def _game_extras_from_info(info: dict, improved: bool) -> dict | None:
    """Collect per-game telemetry from an episode ``info`` dict (issue #444).

    Games may also put a small dict of scalars in ``info["episode_metrics"]``;
    its entries are copied in as they are.

    Returns the ``GreedySimResult.game_extras`` payload, or ``None`` when the
    game reports none of it.  The large series / build-order lists are kept
    only for improving sims so memory stays bounded across a long run.
    """
    extras = {
        "action_counts": info.get("episode_action_counts"),
        "obs_averages": info.get("episode_obs_averages"),
        "xy_hist": info.get("episode_xy_hist"),
        "skipped_frames": _episode_skipped_frames(info),
        "supply_capped_fraction": info.get("episode_supply_capped_fraction"),
        "off_track_step_fraction": info.get("episode_off_track_step_fraction"),
        "ever_off_track": info.get("episode_ever_off_track"),
        "native_return": info.get("episode_native_return"),
        # Marks finish_time_s as race-clock time (older TMNF saves hold wall-clock).
        "finish_time_clock": "race" if info.get("finish_time_s") is not None else None,
        # Which rule timed it, for games that say (TMNF: "game", issue #599).
        "finish_time_source": info.get("finish_time_source"),
    }
    if improved:
        extras["build_order"] = info.get("episode_build_order")
        extras["army_count_series"] = info.get("episode_army_series")
        extras["resource_series"] = info.get("episode_resource_series")
    extras.update(info.get("episode_metrics") or {})
    extras = {k: v for k, v in extras.items() if v is not None}
    return extras or None


def _log_action_breakdown(info: dict, cmp_for_fn: Callable[[int, float], str]) -> None:
    """Log the per-action frequency breakdown, grouped by category and aligned.

    Shared by the NEW BEST and periodic-stats logging paths so both render an
    identical, column-aligned layout (labels padded to a common width so the
    count / percentage columns line up under each category heading).  When the
    game supplies ``episode_action_category_map`` the actions are grouped under
    ``[category]`` headings; otherwise they fall back to a single flat list
    ordered by frequency.

    *cmp_for_fn(fn_idx, pct)* returns the trailing comparison annotation for an
    action (e.g. ``" (prev 12.3%)"`` or ``" (+1.2pp vs best)"``); return ``""``
    for none.
    """
    ac = info.get("episode_action_counts")
    if not ac:
        return
    total = sum(ac.values())
    if total <= 0:
        return

    name_map: dict = info.get("episode_action_name_map") or {}
    cat_map: dict = info.get("episode_action_category_map") or {}

    # Pad every label to the widest one so the "= count (pct%)" columns align.
    label_w = max(len(name_map.get(fn_idx, str(fn_idx))) for fn_idx in ac)

    def _emit(fn_idx: int, count: int, indent: str) -> None:
        label = name_map.get(fn_idx, str(fn_idx))
        pct = 100.0 * count / total
        cmp_s = cmp_for_fn(fn_idx, pct)
        logger.info("%s%-*s = %4d (%5.1f%%)%s", indent, label_w, label, count, pct, cmp_s)

    if cat_map:
        _KNOWN_CATS = ["move", "attack", "build", "train", "upgrade"]
        cat_groups: dict[str, list[int]] = {}
        for fn_idx in ac:
            cat = cat_map.get(fn_idx, "other")
            cat_groups.setdefault(cat, []).append(fn_idx)
        unknown_cats = sorted(c for c in cat_groups if c not in _KNOWN_CATS)
        for cat in _KNOWN_CATS + unknown_cats:
            entries = cat_groups.get(cat)
            if not entries:
                continue
            logger.info("    [%s]", cat)
            for fn_idx in sorted(entries, key=lambda i: name_map.get(i, str(i))):
                _emit(fn_idx, ac[fn_idx], "      ")
    else:
        for fn_idx, count in sorted(ac.items(), key=lambda x: -x[1]):
            _emit(fn_idx, count, "    ")


def _log_new_best_details(info: dict, prev_best_info: dict | None) -> None:
    """Log expanded breakdown for a newly-achieved best reward.

    Logged at INFO level immediately after the NEW BEST headline.  Each metric
    is compared with the previous best in parentheses where *prev_best_info* is
    available.  Groups emitted (only when the relevant data are present):

    1. Reward-component breakdown (``episode_reward_components``)
    2. Action-frequency breakdown (``episode_action_counts``)
    3. Task metrics: track progress, mean lateral offset, finish time (info-key based)
    4. Kill stats: enemy units/structures destroyed (info-key based)
    5. Per-game state averages: any keys present in ``episode_obs_averages``
    """
    prev: dict = prev_best_info or {}

    # 1. Reward-component breakdown -----------------------------------------
    rc = info.get("episode_reward_components")
    if rc:
        prev_rc: dict = prev.get("episode_reward_components") or {}
        terminal = float(rc.get("terminal", 0.0))
        prev_terminal = float(prev_rc.get("terminal", 0.0))
        for k, v in sorted(rc.items()):
            if k == "terminal":
                continue
            if abs(v) > 0.001 or k == "score":
                pv = prev_rc.get(k)
                cmp_s = f" (prev {pv:+.1f})" if pv is not None else ""
                logger.info("    %s=%+.1f%s", k, v, cmp_s)

        win_bonus = terminal if terminal > 0 else 0.0
        loss_penalty = terminal if terminal < 0 else 0.0
        prev_win_bonus = prev_terminal if prev_terminal > 0 else 0.0
        prev_loss_penalty = prev_terminal if prev_terminal < 0 else 0.0
        if win_bonus != 0.0:
            if "terminal" in prev_rc:
                logger.info("    win_bonus=%+.1f (prev %+.1f)", win_bonus, prev_win_bonus)
            else:
                logger.info("    win_bonus=%+.1f", win_bonus)
        if loss_penalty != 0.0:
            if "terminal" in prev_rc:
                logger.info("    loss_penalty=%+.1f (prev %+.1f)", loss_penalty, prev_loss_penalty)
            else:
                logger.info("    loss_penalty=%+.1f", loss_penalty)

    # 2. Action-frequency breakdown (any game may populate episode_action_counts)
    prev_ac: dict = prev.get("episode_action_counts") or {}
    prev_total = sum(prev_ac.values()) if prev_ac else 0

    def _cmp_vs_prev(fn_idx: int, pct: float) -> str:
        if prev_total <= 0:
            return ""
        # Keys are ints from env.step(); str fallback handles any
        # JSON-deserialised prev_best_info where keys became strings.
        ppct = 100.0 * prev_ac.get(fn_idx, prev_ac.get(str(fn_idx), 0)) / prev_total
        return f" (prev {ppct:.1f}%)"

    _log_action_breakdown(info, _cmp_vs_prev)

    # 3. Task metrics — adapters populate info["episode_task_metrics"] as a
    #    dict of {label: formatted_string} so framework stays game-agnostic.
    task_metrics: dict[str, str] = info.get("episode_task_metrics") or {}
    if task_metrics:
        prev_task: dict[str, str] = prev.get("episode_task_metrics") or {}
        parts = []
        for k, v in task_metrics.items():
            prev_v = prev_task.get(k)
            cmp_s = f" (prev {prev_v})" if prev_v is not None else ""
            parts.append(f"{k}={v}{cmp_s}")
        logger.info("    %s", "  ".join(parts))

    # 4. Kill stats — suppressed when no kills occurred ----------------------
    kills = info.get("episode_killed_value_units")
    if kills is not None:
        struct_kills = info.get("episode_killed_value_structures", 0.0)
        if kills > 0.5 or struct_kills > 0.5:
            prev_kills = prev.get("episode_killed_value_units")
            cmp_s = f" (prev {prev_kills:.0f})" if prev_kills is not None else ""
            prev_struct = prev.get("episode_killed_value_structures")
            struct_cmp_s = f" (prev {prev_struct:.0f})" if prev_struct is not None else ""
            logger.info(
                "    kills: units=%d%s  structures=%d%s",
                int(kills),
                cmp_s,
                int(struct_kills),
                struct_cmp_s,
            )

    # 5. Per-game state averages (any key in episode_obs_averages) ---------------
    obs_avgs = info.get("episode_obs_averages")
    if obs_avgs:
        prev_avgs: dict = prev.get("episode_obs_averages") or {}
        for k in sorted(obs_avgs):
            v = obs_avgs.get(k)
            if v is not None and abs(v) > 0.001:
                pv = prev_avgs.get(k)
                cmp_s = f" (prev {pv:.1f})" if pv is not None else ""
                logger.info("    %s=%.1f%s", k, v, cmp_s)


def _log_periodic_stats(info: dict, sim: int) -> None:
    """Log reward component breakdown and action ratios at a periodic sim interval.

    Emitted at INFO level.  Action percentages are annotated with their delta
    versus the best episode seen so far (Δ vs best), read from the module-level
    _stats_best container which each greedy loop keeps current.
    """
    logger.info("  [stats @ sim %d]", sim)

    rc = info.get("episode_reward_components")
    if rc:
        terminal = float(rc.get("terminal", 0.0))
        for k, v in sorted(rc.items()):
            if k == "terminal":
                continue
            if abs(v) > 0.001 or k == "score":
                logger.info("    %s=%+.1f", k, v)
        if terminal != 0.0:
            if terminal > 0:
                logger.info("    win_bonus=%+.1f", terminal)
            else:
                logger.info("    loss_penalty=%+.1f", terminal)

    best_ac: dict = (_stats_best[0] or {}).get("episode_action_counts") or {}
    best_total = sum(best_ac.values()) if best_ac else 0

    def _cmp_vs_best(fn_idx: int, pct: float) -> str:
        if best_total <= 0:
            return ""
        best_pct = 100.0 * best_ac.get(fn_idx, 0) / best_total
        delta = pct - best_pct
        if abs(delta) < 0.1:
            return ""
        return f" ({delta:+.1f}pp vs best)"

    _log_action_breakdown(info, _cmp_vs_best)


def _print_action_stats(throttle_counts: list[int], turning_steps: int, steps: int) -> None:
    if steps == 0:
        return
    b, c, a = throttle_counts
    logger.debug(
        "throttle — brake: %4.1f%%  coast: %4.1f%%  accel: %4.1f%%    steer — straight: %4.1f%%  turning: %4.1f%%",
        100 * b / steps,
        100 * c / steps,
        100 * a / steps,
        100 * (steps - turning_steps) / steps,
        100 * turning_steps / steps,
    )


def _scaled_episode_time(sim: int, n_total: int, max_time_s: float) -> float:
    """4-step schedule: 25%→50%→75%→100% of max_time_s by quarter of training."""
    quarter = n_total / 4
    if sim <= quarter:
        return max_time_s * 0.25
    elif sim <= 2 * quarter:
        return max_time_s * 0.5
    elif sim <= 3 * quarter:
        return max_time_s * 0.75
    return max_time_s


class _BaselineLength:
    """Remembers the episode length the incumbent's best reward was measured at.

    ``_scaled_episode_time`` ramps the episode length up during a run, and
    rewards from different lengths are not comparable (a long episode can earn
    far more -- or, for negative-shaped rewards, far less -- than a short one).
    Loops call :meth:`stale` each time they set the length: it returns True when
    the length differs from the one the stored best reward was measured at, in
    which case the loop must re-baseline before comparing again.  The initial
    length is the full length: cold-start rewards and champions loaded from a
    previous run were measured there.
    """

    def __init__(self, length: float | None) -> None:
        self._length = length

    @property
    def length(self) -> float | None:
        return self._length

    def stale(self, new_length: float | None) -> bool:
        if new_length is None or self._length is None:
            return False
        changed = abs(new_length - self._length) > 1e-9
        self._length = new_length
        return changed


def _rescore_champion(
    env,
    policy,
    eval_episodes: int,
    *,
    evaluator: Any,
    episode_time_limit_s: float,
    warmup_action: np.ndarray | None,
    warmup_steps: int,
    live_monitor: Any,
) -> float:
    """Re-score a population policy's champion at the new episode length.

    Population methods never re-sample their champion, so after a length change
    the old ``champion_reward`` is stale and the champion has to be scored
    again (``eval_episodes`` episodes, averaged like any individual) to give new
    offspring a like-for-like bar.  Without a champion object (nothing to
    score) the stale baseline is dropped instead.  Updates and returns the
    policy's champion reward.
    """
    champion = getattr(policy, "_champion", None)
    if champion is None:
        policy._champion_reward = float("-inf")
        return policy._champion_reward
    old_reward = policy._champion_reward
    if evaluator is not None:
        # One evaluator call so worker episode lengths match the new length.
        reward = _evaluate_with_evaluator(
            evaluator,
            [champion],
            eval_episodes,
            warmup_action=warmup_action,
            warmup_steps=warmup_steps,
            episode_time_limit_s=episode_time_limit_s,
        ).rewards[0]
    else:
        rewards: list[float] = []
        for _ in range(eval_episodes):
            obs, reset_info = env.reset()
            ep = _run_episode(
                env,
                champion,
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )
            rewards.append(ep.reward)
        reward = sum(rewards) / len(rewards)
    policy._champion_reward = float(reward)
    logger.info(
        "  [ramp] episode length changed -- champion re-evaluated: %+.1f (was %+.1f at the old length)",
        reward,
        old_reward,
    )
    return policy._champion_reward


def _confirm_champion(
    env,
    policy,
    previous: Any,
    previous_reward: float,
    *,
    confirm_episodes: int,
    seed: int | None,
    evaluator: Any,
    episode_time_limit_s: float | None,
    warmup_action: np.ndarray | None,
    warmup_steps: int,
    live_monitor: Any,
) -> tuple[bool, int]:
    """Re-score a new champion against *previous* before it takes the title.

    Called after the policy's update has replaced ``policy._champion``.  Both
    play *confirm_episodes* further episodes (the same ones when *seed* is set)
    and the challenger keeps the title only with a strictly higher mean there.
    The generation episodes that picked it do not count.

    With *seed* the champion reward stays on the generation episodes, where the
    next generation re-scores it anyway.  Without it the stored reward is the
    bar for later challengers, so it becomes the title holder's mean on the
    confirmation episodes.

    A random start's placeholder champion (``policy._placeholder`` with no
    reward yet) has never been saved, so it is not defended: the first winner
    takes the title and goes to disk.  A champion loaded from file also starts
    without a reward, and is defended.

    Returns ``(champion_changed, env_steps_played)``.
    """
    challenger, challenger_reward = policy._champion, policy._champion_reward
    never_saved = previous is getattr(policy, "_placeholder", None) and not math.isfinite(previous_reward)
    if previous is None or never_saved:
        return True, 0
    if challenger is previous:
        if seed is None and math.isfinite(previous_reward):
            # The champion out-scored itself (a genetic elite): luck, not a new bar.
            policy._champion_reward = previous_reward
            return False, 0
        return True, 0
    # Hold the title until the challenger has won it, so an interrupted
    # confirmation leaves the old champion in place.
    policy._champion, policy._champion_reward = previous, previous_reward

    if evaluator is not None:
        batch = _evaluate_with_evaluator(
            evaluator,
            [challenger, previous],
            confirm_episodes,
            warmup_action=warmup_action,
            warmup_steps=warmup_steps,
            episode_time_limit_s=episode_time_limit_s,
            episode_seed=seed,
        )
        scores, steps = batch.rewards, batch.total_steps
    else:
        scores, steps = [], 0
        for individual in (challenger, previous):
            total = 0.0
            for episode in range(confirm_episodes):
                if seed is not None:
                    env.set_episode_seed(seed, episode)
                obs, reset_info = env.reset()
                ep = _run_episode(
                    env,
                    individual,
                    obs,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    reset_info=reset_info,
                    live_monitor=live_monitor,
                )
                total += ep.reward
                steps += ep.total_steps
            scores.append(total / confirm_episodes)

    new_score, old_score = scores
    # A failed worker reports -inf: never swap on a comparison with one.
    won = math.isfinite(new_score) and math.isfinite(old_score) and new_score > old_score
    logger.info(
        "  [confirm] challenger %+.1f vs champion %+.1f over %d episodes -- %s",
        new_score,
        old_score,
        confirm_episodes,
        "replaced" if won else "champion kept",
    )
    if won:
        policy._champion = challenger
        policy._champion_reward = challenger_reward
    if seed is None:
        score = new_score if won else old_score
        if math.isfinite(score):
            policy._champion_reward = float(score)
    return won, steps


def _reevaluate_incumbent(
    env,
    policy,
    old_reward: float,
    *,
    warmup_action: np.ndarray | None,
    warmup_steps: int,
    live_monitor: Any,
) -> float:
    """Re-score the incumbent for one episode at the env's current length."""
    obs, reset_info = env.reset()
    ep = _run_episode(
        env,
        policy,
        obs,
        warmup_action=warmup_action,
        warmup_steps=warmup_steps,
        reset_info=reset_info,
        live_monitor=live_monitor,
    )
    logger.info(
        "  [ramp] episode length changed -- incumbent re-evaluated: %+.1f (was %+.1f at the old length)",
        ep.reward,
        old_reward,
    )
    return ep.reward


# ---------------------------------------------------------------------------
# Probe phase
# ---------------------------------------------------------------------------


def _run_probes(
    env,
    probe_actions: list[ProbeAction],
    probe_in_game_s: float,
    speed: float,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
) -> ProbePhaseResult:
    saved_limit = env.get_episode_time_limit()
    # Envs that time episodes on the game's own clock (TMNF) take in-game seconds.
    game_time = getattr(env, "time_limit_in_game_seconds", False) is True
    probe_length = probe_in_game_s if game_time else probe_in_game_s / speed
    env.set_episode_time_limit(probe_length)

    logger.info(
        "No weights file — running %d probe episodes (%ss each) to establish baseline.",
        len(probe_actions),
        probe_in_game_s,
    )

    results: dict[int, float] = {}
    probe_results: list[ProbeResult] = []

    try:
        for i, probe_action in enumerate(probe_actions):
            logger.info("Probe %d/%d: %s", i + 1, len(probe_actions), probe_action.name)
            obs, reset_info = env.reset()
            ep: EpisodeResult = _run_episode(
                env,
                _ConstantPolicy(probe_action.action),
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )
            results[i] = ep.reward
            probe_results.append(
                ProbeResult(
                    action_idx=i,
                    action_name=probe_action.name,
                    reward=ep.reward,
                    trace=ep.trace,
                )
            )
    finally:
        if saved_limit is not None:
            env.set_episode_time_limit(saved_limit)

    best_idx = max(results, key=lambda i: results[i])

    # Cold-start runs at the full episode length, the probes at the (shorter)
    # probe length; rewards from different lengths are not comparable, so
    # re-measure the best probe action once at full length for a like-for-like
    # floor.  Skipped (behaviour unchanged) when the env has no adjustable
    # limit or the lengths already match.
    full_length_reward: float | None = None
    if saved_limit is not None and abs(saved_limit - probe_length) > 1e-9:
        logger.info(
            "Re-measuring best probe action (%s) at full episode length for a like-for-like floor.",
            probe_actions[best_idx].name,
        )
        obs, reset_info = env.reset()
        full_ep: EpisodeResult = _run_episode(
            env,
            _ConstantPolicy(probe_actions[best_idx].action),
            obs,
            warmup_action=warmup_action,
            warmup_steps=warmup_steps,
            reset_info=reset_info,
            live_monitor=live_monitor,
        )
        full_length_reward = full_ep.reward
        logger.info("Probe floor at full length: %+.1f", full_length_reward)

    logger.info("Probe results:")
    for i, r in results.items():
        marker = " <-- best" if i == best_idx else ""
        logger.info("  action %d (%-15s)  reward=%+.1f%s", i, probe_actions[i].name, r, marker)
    logger.info("Probe best: %+.1f", results[best_idx])
    time.sleep(1)
    return ProbePhaseResult(
        best_reward=results[best_idx],
        probe_results=probe_results,
        full_length_reward=full_length_reward,
    )


# ---------------------------------------------------------------------------
# Cold-start search
# ---------------------------------------------------------------------------


def _cold_start_search(
    env,
    obs_spec: ObsSpec,
    head_names: list[str],
    probe_best_reward: float,
    weights_file: str,
    mutation_scale: float,
    mutation_share: float = 1.0,
    n_restarts: int = 5,
    sims_per_restart: int = 10,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
) -> ColdStartPhaseResult:
    overall_best_policy = None
    overall_best_reward = float("-inf")
    restart_results: list[ColdStartRestartResult] = []

    logger.info(
        "=== Cold-start — up to %d restarts × %d sims  target: %+.1f ===",
        n_restarts,
        sims_per_restart,
        probe_best_reward,
    )

    for restart in range(1, n_restarts + 1):
        logger.info("-- Restart %d/%d: random init --", restart, n_restarts)

        rng = np.random.default_rng()
        names = obs_spec.names
        random_cfg = {f"{h}_weights": {n: float(rng.standard_normal()) for n in names} for h in head_names}
        local_best_policy = WeightedLinearPolicy.from_cfg(random_cfg, obs_spec, head_names)
        local_best_reward = float("-inf")
        sim_results: list[ColdStartSimResult] = []

        for sim in range(1, sims_per_restart + 1):
            candidate = local_best_policy.mutated(scale=mutation_scale, share=mutation_share)
            obs, reset_info = env.reset()
            ep: EpisodeResult = _run_episode(
                env,
                candidate,
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )
            sim_results.append(
                ColdStartSimResult(
                    sim=sim,
                    reward=ep.reward,
                    throttle_counts=list(ep.throttle_counts),
                    total_steps=ep.total_steps,
                    trace=ep.trace,
                    termination_reason=ep.info.get("termination_reason"),
                )
            )
            if ep.reward > local_best_reward:
                local_best_reward = ep.reward
                local_best_policy = candidate
            if ep.reward > overall_best_reward:
                overall_best_reward = ep.reward
                overall_best_policy = candidate

        beat = local_best_reward > probe_best_reward
        logger.info(
            "Restart %d best: %+.1f  (%s probe floor %+.1f)",
            restart,
            local_best_reward,
            "beats" if beat else "below",
            probe_best_reward,
        )
        restart_results.append(
            ColdStartRestartResult(
                restart=restart,
                sims=sim_results,
                best_reward=local_best_reward,
                beat_probe_floor=beat,
            )
        )
        if overall_best_policy is not None:
            overall_best_policy.save(weights_file)
        if beat:
            logger.info("Beat probe floor — ending cold-start early.")
            break

    if overall_best_policy is None:
        overall_best_policy = WeightedLinearPolicy(obs_spec, head_names, weights_file)
        overall_best_policy.save(weights_file)

    logger.info("Cold-start complete — best: %+.1f  → %s", overall_best_reward, weights_file)
    return ColdStartPhaseResult(
        policy=overall_best_policy,
        best_reward=overall_best_reward,
        restart_results=restart_results,
    )


# ---------------------------------------------------------------------------
# Replay saving (no-op for games that do not implement save_replay)
# ---------------------------------------------------------------------------


def _replay_dir(weights_file: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(weights_file)), "replays")


def _next_best_prefix(weights_file: str, replay_dir: str) -> str:
    """Return the next sequential experiment_best-N prefix."""
    experiment_name = os.path.basename(os.path.dirname(os.path.abspath(weights_file)))
    n = 0
    if os.path.isdir(replay_dir):
        pat = re.compile(rf"^{re.escape(experiment_name)}_best-(\d+)")
        nums = [int(m.group(1)) for f in os.listdir(replay_dir) if (m := pat.match(f))]
        n = max(nums, default=0)
    return f"{experiment_name}_best-{n + 1:02d}"


def _try_save_replay(env, weights_file: str) -> None:
    """Save the current episode's replay for single-episode-per-sim loops.

    Used by NeuralNetPolicy and Q-learning loops where exactly one episode
    runs per sim, so the episode that triggered the new-best is still current
    at the point of the call.  Multi-episode loops (ES, genetic, CMA-ES) use
    _save_candidate_replay / _finalize_candidate_replay instead.
    """
    if not hasattr(env, "save_replay"):
        return
    rdir = _replay_dir(weights_file)
    prefix = _next_best_prefix(weights_file, rdir)
    try:
        saved = env.save_replay(rdir, prefix=prefix)
        if saved:
            logger.info("  [replay] saved → %s", saved)
        else:
            logger.info("  [replay] save_replay returned None (skipped).")
    except Exception as exc:
        logger.warning("  [replay] save failed: %s", exc)


def _save_candidate_replay(env, weights_file: str) -> str | None:
    """Speculatively save the current episode to a temp candidate file.

    Called in multi-episode loops immediately after a potentially-best episode
    and before the next env.reset() overwrites the SC2 replay.  Returns the
    candidate path (``<replay_dir>/_candidate.SC2Replay``) or None when the
    env does not support replay saving or the save fails.
    """
    if not hasattr(env, "save_replay"):
        return None
    rdir = _replay_dir(weights_file)
    try:
        return env.save_replay(rdir, prefix="_candidate")
    except Exception as exc:
        logger.warning("  [replay] candidate save failed: %s", exc)
        return None


def _finalize_candidate_replay(candidate_path: str | None, weights_file: str) -> None:
    """Rename a candidate replay to the next sequential best-N name.

    Called after the winner of a multi-episode sim/generation is confirmed.
    No-op when candidate_path is None or the file no longer exists.
    """
    if not candidate_path:
        return
    if not os.path.exists(candidate_path):
        logger.debug("  [replay] candidate file missing — skipping finalize.")
        return
    rdir = os.path.dirname(candidate_path)
    ext = os.path.splitext(candidate_path)[1]
    dest = os.path.join(rdir, _next_best_prefix(weights_file, rdir) + ext)
    try:
        os.rename(candidate_path, dest)
        logger.info("  [replay] saved → %s", dest)
    except Exception as exc:
        logger.warning("  [replay] finalize failed: %s", exc)


def _discard_candidate_replay(candidate_path: str | None) -> None:
    """Delete a temporary candidate replay file. No-op if None or missing."""
    if candidate_path and os.path.exists(candidate_path):
        try:
            os.remove(candidate_path)
        except Exception:
            pass


def resume_weights_path(weights_file: str) -> str:
    """Latest learner state of an online (q_learning loop) policy under a run budget.

    Kept apart from *weights_file*, which stays the best-scoring snapshot that
    ``--play`` / ``--eval`` load.
    """
    return os.path.join(os.path.dirname(weights_file), "resume", os.path.basename(weights_file))


def _theta_path(weights_file: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(weights_file)), "es_theta.npy")


def _save_resume_state(policy: Any, weights_file: str, *, weights: bool = False) -> None:
    """Persist what a later invocation needs to continue from here (see run_budget)."""
    if weights:
        os.makedirs(os.path.dirname(os.path.abspath(weights_file)), exist_ok=True)
        policy.save(weights_file)
    policy.save_trainer_state(_trainer_state_path(weights_file))


def _save_es_state(policy: Any, weights_file: str, theta: np.ndarray) -> None:
    """``_save_resume_state`` plus the ES search centre, which drifts away from the champion."""
    _save_resume_state(policy, weights_file)
    with atomic_path(_theta_path(weights_file)) as tmp:
        np.save(tmp, theta)


def _restore_champion_reward(policy: Any, budget: RunBudget) -> None:
    """Carry the previous chunk's champion score so a worse candidate cannot replace it."""
    if budget.best_reward > policy.champion_reward:
        policy._champion_reward = budget.best_reward


# ---------------------------------------------------------------------------
# Greedy loops
# ---------------------------------------------------------------------------


def _greedy_loop(
    env,
    policy: BasePolicy,
    n_sims: int,
    mutation_scale: float,
    weights_file: str,
    best_reward: float = float("-inf"),
    learning_rate: float = 0.01,
    mutation_share: float = 1.0,
    adaptive_mutation: bool = True,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
    patience: int = 0,
    log_stats_every_n_sims: int = 0,
    self_play_manager: Any = None,
    budget: RunBudget | None = None,
) -> GreedyLoopResult:
    """ES gradient-estimation loop for WeightedLinearPolicy / NeuralNetPolicy."""
    budget = budget or RunBudget()
    ADAPT_WINDOW = 20
    ADAPT_UP = 1.2
    ADAPT_DOWN = 0.85
    SCALE_MIN = 0.001
    SCALE_MAX = 1.0
    current_scale = budget.mutation_scale or mutation_scale
    best_reward = max(best_reward, budget.best_reward)
    improvement_history: deque[bool] = deque(maxlen=ADAPT_WINDOW)

    best_policy = policy
    greedy_sims: list[GreedySimResult] = []
    retention = SimRetention(None if budget.active else MAX_BULK_SIMS)

    if not isinstance(best_policy, WeightedLinearPolicy):
        # Single-candidate hill-climbing for NeuralNetPolicy / SC2NeuralNetPolicy
        # and any future non-linear hill-climbing policy
        full_episode_time_s = env.get_episode_time_limit()
        baseline_len = _BaselineLength(budget.baseline_s or full_episode_time_s)
        no_improve_streak = 0
        early_stopped = False
        early_stop_sim = None
        best_info: dict = {}
        _stats_best[0] = None
        try:
            for sim in range(budget.done + 1, n_sims + 1):
                if budget.exhausted(sim - 1):
                    break
                candidate = best_policy.mutated(scale=current_scale)
                logger.info("--- Sim %d/%d ---", sim, n_sims)
                if full_episode_time_s is not None:
                    sim_t = _scaled_episode_time(sim, n_sims, full_episode_time_s)
                    env.set_episode_time_limit(sim_t)
                    if baseline_len.stale(sim_t) and math.isfinite(best_reward):
                        best_reward = _reevaluate_incumbent(
                            env,
                            best_policy,
                            best_reward,
                            warmup_action=warmup_action,
                            warmup_steps=warmup_steps,
                            live_monitor=live_monitor,
                        )
                obs, reset_info = env.reset()
                ep: EpisodeResult = _run_episode(
                    env,
                    candidate,
                    obs,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    reset_info=reset_info,
                    live_monitor=live_monitor,
                )
                improved = ep.reward > best_reward
                if improved:
                    prev_best = best_reward
                    best_reward = ep.reward
                    best_policy = candidate
                    best_policy.save(weights_file)
                    best_policy.save_trainer_state(_trainer_state_path(weights_file))
                    _try_save_replay(env, weights_file)
                    verdict = f"NEW BEST  {ep.reward:+.1f}  (was {prev_best:+.1f})"
                    logger.info("  >> %s", verdict)
                    _log_new_best_details(ep.info, best_info)
                    best_info = ep.info
                    _stats_best[0] = ep.info
                else:
                    verdict = f"no improvement  r={ep.reward:+.1f}  best={best_reward:+.1f}"
                    logger.debug("  >> %s", verdict)
                if log_stats_every_n_sims > 0 and sim % log_stats_every_n_sims == 0:
                    _log_periodic_stats(ep.info, sim)
                if self_play_manager is not None:
                    _new_opp = self_play_manager.step(best_policy, improved)
                    if _new_opp is not None:
                        env.set_opponent_policy(_new_opp)
                improvement_history.append(improved)
                _maybe_adapt_scale(
                    improvement_history,
                    current_scale,
                    sim,
                    ADAPT_WINDOW,
                    ADAPT_UP,
                    ADAPT_DOWN,
                    SCALE_MIN,
                    SCALE_MAX,
                    adaptive_mutation,
                    _set := [],
                )
                if _set:
                    current_scale = _set[0]
                greedy_sims.append(
                    GreedySimResult(
                        sim=sim,
                        reward=ep.reward,
                        improved=improved,
                        throttle_counts=list(ep.throttle_counts),
                        total_steps=ep.total_steps,
                        trace=ep.trace,
                        canonical_score=ep.trace.canonical_score if ep.trace else None,
                        weights=_sim_weights(candidate.to_cfg()),
                        final_track_progress=ep.info.get("track_progress", 0.0),
                        laps_completed=ep.info.get("laps_completed", 0),
                        mutation_scale=current_scale,
                        termination_reason=ep.info.get("termination_reason"),
                        finish_time_s=_finish_time_from_info(ep.info),
                        mean_abs_lateral_offset=ep.info.get("mean_abs_lateral_offset"),
                        reward_components=ep.info.get("episode_reward_components"),
                        game_extras=_game_extras_from_info(ep.info, improved),
                    )
                )
                retention.add(greedy_sims[-1])
                budget.tick(
                    sim,
                    best_reward,
                    target=n_sims,
                    baseline_s=baseline_len.length,
                    save=partial(_save_resume_state, best_policy, weights_file),
                    mutation_scale=current_scale,
                )
                no_improve_streak = 0 if improved else no_improve_streak + 1
                if patience > 0 and no_improve_streak >= patience:
                    logger.info(
                        "Early stopping: no improvement in last %d sims (best=%.1f). Stopping at sim %d/%d.",
                        patience,
                        best_reward,
                        sim,
                        n_sims,
                    )
                    early_stopped = True
                    early_stop_sim = sim
                    break
        except KeyboardInterrupt:
            logger.warning("Training interrupted.")
        return GreedyLoopResult(
            policy=best_policy,
            best_reward=best_reward,
            greedy_sims=greedy_sims,
            early_stopped=early_stopped,
            early_stop_sim=early_stop_sim,
        )

    if not isinstance(best_policy, WeightedLinearPolicy):
        raise TypeError(f"Unsupported policy for _greedy_loop: {type(best_policy).__name__}")

    # ES mirrored-perturbation loop
    rng = np.random.default_rng()
    theta = best_policy.to_flat()
    if budget.active and budget.done and os.path.exists(_theta_path(weights_file)):
        saved_theta = np.load(_theta_path(weights_file))
        if saved_theta.shape == theta.shape:
            theta = saved_theta.astype(theta.dtype)
    full_episode_time_s = env.get_episode_time_limit()
    has_episode_time_limit = full_episode_time_s is not None
    baseline_len = _BaselineLength(budget.baseline_s or full_episode_time_s)
    no_improve_streak = 0
    early_stopped = False
    early_stop_sim = None
    best_info_logged: dict = {}
    _stats_best[0] = None

    try:
        for sim in range(budget.done + 1, n_sims + 1):
            if budget.exhausted(sim - 1):
                break
            eps = rng.standard_normal(len(theta)).astype(np.float32) * current_scale
            policy_plus = best_policy.with_flat(theta + eps)
            policy_minus = best_policy.with_flat(theta - eps)

            if has_episode_time_limit:
                sim_t = _scaled_episode_time(sim, n_sims, full_episode_time_s)
                env.set_episode_time_limit(sim_t)
                if baseline_len.stale(sim_t) and math.isfinite(best_reward):
                    best_reward = _reevaluate_incumbent(
                        env,
                        best_policy,
                        best_reward,
                        warmup_action=warmup_action,
                        warmup_steps=warmup_steps,
                        live_monitor=live_monitor,
                    )

            obs, reset_info = env.reset()
            ep_plus: EpisodeResult = _run_episode(
                env,
                policy_plus,
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )
            # Capture the plus replay before env.reset() starts the minus episode
            # and overwrites it in the SC2 process.
            _plus_candidate = _save_candidate_replay(env, weights_file) if ep_plus.reward > best_reward else None
            obs, reset_info = env.reset()
            ep_minus: EpisodeResult = _run_episode(
                env,
                policy_minus,
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )

            theta += learning_rate * (ep_plus.reward - ep_minus.reward) * eps

            if ep_plus.reward >= ep_minus.reward:
                best_ep, best_cand = ep_plus, policy_plus
                # Minus episode is now current in SC2 but plus won — use the
                # pre-saved plus candidate; minus replay is not needed.
                _winner_candidate = _plus_candidate
            else:
                best_ep, best_cand = ep_minus, policy_minus
                # Minus won and its replay is still current — save it now.
                _discard_candidate_replay(_plus_candidate)
                _winner_candidate = _save_candidate_replay(env, weights_file) if ep_minus.reward > best_reward else None

            improved = False
            if best_ep.reward > best_reward:
                prev_best = best_reward
                best_reward = best_ep.reward
                best_policy = best_cand
                best_policy.save(weights_file)
                best_policy.save_trainer_state(_trainer_state_path(weights_file))
                _finalize_candidate_replay(_winner_candidate, weights_file)
                improved = True
                verdict = (
                    f"NEW BEST  {best_ep.reward:+.1f}  (was {prev_best:+.1f})"
                    f"  gradient={ep_plus.reward - ep_minus.reward:+.1f}"
                )
                logger.info("  >> %s", verdict)
                _log_new_best_details(best_ep.info, best_info_logged)
                best_info_logged = best_ep.info
                _stats_best[0] = best_ep.info
            else:
                _discard_candidate_replay(_winner_candidate)
                verdict = (
                    f"no improvement  +ε={ep_plus.reward:+.1f}  -ε={ep_minus.reward:+.1f}  best={best_reward:+.1f}"
                )
                logger.debug("  >> %s", verdict)
            if log_stats_every_n_sims > 0 and sim % log_stats_every_n_sims == 0:
                _log_periodic_stats(best_ep.info, sim)

            if self_play_manager is not None:
                _new_opp = self_play_manager.step(best_policy, improved)
                if _new_opp is not None:
                    env.set_opponent_policy(_new_opp)

            improvement_history.append(improved)
            if adaptive_mutation and len(improvement_history) == ADAPT_WINDOW and sim % ADAPT_WINDOW == 0:
                p = sum(improvement_history) / ADAPT_WINDOW
                prev_scale = current_scale
                if p > 1 / 5:
                    current_scale = min(current_scale * ADAPT_UP, SCALE_MAX)
                elif p < 1 / 5:
                    current_scale = max(current_scale * ADAPT_DOWN, SCALE_MIN)
                if current_scale != prev_scale:
                    logger.info(
                        "  [adaptive] scale %.4f → %.4f  (success_rate=%.2f)",
                        prev_scale,
                        current_scale,
                        p,
                    )

            greedy_sims.append(
                GreedySimResult(
                    sim=sim,
                    reward=best_ep.reward,
                    improved=improved,
                    throttle_counts=list(best_ep.throttle_counts),
                    total_steps=best_ep.total_steps,
                    trace=best_ep.trace,
                    canonical_score=best_ep.trace.canonical_score if best_ep.trace else None,
                    weights=_sim_weights(best_cand.to_cfg()),
                    final_track_progress=best_ep.info.get("track_progress", 0.0),
                    laps_completed=best_ep.info.get("laps_completed", 0),
                    mutation_scale=current_scale,
                    termination_reason=best_ep.info.get("termination_reason"),
                    finish_time_s=_finish_time_from_info(best_ep.info),
                    mean_abs_lateral_offset=best_ep.info.get("mean_abs_lateral_offset"),
                    reward_components=best_ep.info.get("episode_reward_components"),
                    game_extras=_game_extras_from_info(best_ep.info, improved),
                )
            )
            retention.add(greedy_sims[-1])
            budget.tick(
                sim,
                best_reward,
                target=n_sims,
                baseline_s=baseline_len.length,
                save=partial(_save_es_state, best_policy, weights_file, theta),
                mutation_scale=current_scale,
            )
            no_improve_streak = 0 if improved else no_improve_streak + 1
            if patience > 0 and no_improve_streak >= patience:
                logger.info(
                    "Early stopping: no improvement in last %d sims (best=%.1f). Stopping at sim %d/%d.",
                    patience,
                    best_reward,
                    sim,
                    n_sims,
                )
                early_stopped = True
                early_stop_sim = sim
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted.")

    return GreedyLoopResult(
        policy=best_policy,
        best_reward=best_reward,
        greedy_sims=greedy_sims,
        early_stopped=early_stopped,
        early_stop_sim=early_stop_sim,
    )


def _maybe_adapt_scale(history, current, sim, window, up, down, mn, mx, enabled, out):
    """Mutates *out* to contain the new scale if adaptation fires."""
    if not enabled or len(history) < window or sim % window != 0:
        return
    p = sum(history) / window
    new = current
    if p > 1 / 5:
        new = min(current * up, mx)
    elif p < 1 / 5:
        new = max(current * down, mn)
    if new != current:
        logger.info("  [adaptive] scale %.4f → %.4f  (success_rate=%.2f)", current, new, p)
    out.append(new)


def _evaluate_with_evaluator(
    evaluator: Any,
    individuals: list,
    eval_episodes: int,
    *,
    warmup_action: np.ndarray | None,
    warmup_steps: int,
    episode_time_limit_s: float | None,
    episode_seed: int | None = None,
    n_ranked: int | None = None,
) -> EvaluatorBatch:
    """Score *individuals* in parallel via ParallelEvaluator (issue #229).

    Returns an EvaluatorBatch with the per-individual reward list, the
    summed step count, and the info/trace from the best-scoring individual
    (so generation-level logging in the greedy loops sees metadata for the
    champion of the generation, not an arbitrary one).
    """
    from framework.parallel_eval import Candidate

    candidates = [
        Candidate(
            individual_idx=idx,
            flat_weights=ind.to_flat(),
            eval_episodes=eval_episodes,
            episode_seed=episode_seed,
        )
        for idx, ind in enumerate(individuals)
    ]
    results = evaluator.evaluate(
        candidates,
        warmup_action=warmup_action,
        warmup_steps=warmup_steps,
        episode_time_limit_s=episode_time_limit_s,
    )
    rewards = [r.reward for r in results]
    total_steps = sum(r.total_steps for r in results)
    # Only the first n_ranked are the generation: an appended champion is not.
    best_i = int(np.argmax(rewards[:n_ranked]))
    return EvaluatorBatch(
        rewards=rewards,
        total_steps=total_steps,
        info=results[best_i].info,
        trace=results[best_i].trace,
    )


def _generation_seed(seed_base: int, generation: int) -> int:
    """Episode seed shared by every candidate of *generation* (never 0)."""
    state = np.random.SeedSequence([seed_base, generation]).generate_state(1)
    return int(state[0]) % (2**31 - 1) + 1


def _confirm_seed(seed_base: int, generation: int) -> int:
    """Seed of *generation*'s confirmation episodes, apart from its ranking episodes."""
    state = np.random.SeedSequence([seed_base, generation, 1]).generate_state(1)
    return int(state[0]) % (2**31 - 1) + 1


def _with_champion(policy: Any, individuals: list, episode_seed: int | None) -> list:
    """*individuals*, plus the champion when the generation shares episodes.

    Rewards from different episode sets are not comparable, so with a shared
    seed the champion is scored on the same episodes as its challengers.  A
    champion that is already one of *individuals* is not added twice.
    """
    champion = getattr(policy, "_champion", None)
    if episode_seed is None or champion is None or any(champion is i for i in individuals):
        return list(individuals)
    return [*individuals, champion]


def _split_champion_reward(policy: Any, rewards: list[float], scored: list, n_individuals: int) -> list[float]:
    """Set the champion's reward to its score on this generation's episodes.

    *scored* is what :func:`_with_champion` returned; the first *n_individuals*
    rewards are returned for selection.  A champion that is a population member
    and has no reward yet (the genetic loop's starting placeholder) is left at
    ``-inf``, so that the first generation still records one.
    """
    champion = getattr(policy, "_champion", None)
    for idx, individual in enumerate(scored):
        if individual is champion and math.isfinite(rewards[idx]):
            if idx >= n_individuals or math.isfinite(policy.champion_reward):
                policy._champion_reward = float(rewards[idx])
            break
    return rewards[:n_individuals]


def _with_champion_score(extras: dict | None, policy: Any, episode_seed: int | None) -> dict | None:
    """Add the champion's score on this generation's episodes to *extras*.

    The record describes the generation's best candidate; with a shared seed the
    champion is scored beside it and may be far ahead.
    """
    if episode_seed is None or not math.isfinite(policy.champion_reward):
        return extras
    return {**(extras or {}), "champion_reward": float(policy.champion_reward)}


def _greedy_loop_cmaes(
    env,
    policy,  # CMAESPolicy duck type: sample_population / update_distribution
    n_generations: int,
    weights_file: str,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
    patience: int = 0,
    evaluator: Any = None,
    log_stats_every_n_sims: int = 0,
    self_play_manager: Any = None,
    budget: RunBudget | None = None,
    episode_seed_base: int | None = None,
    confirm_episodes: int = 0,
) -> GreedyLoopResult:
    """CMA-ES loop: sample λ offspring, evaluate each for eval_episodes episodes, update distribution.

    When *evaluator* is a :class:`framework.parallel_eval.ParallelEvaluator`,
    the per-individual evaluation is dispatched to N worker processes
    (issue #229).  Evaluation stays generation-synchronous so the
    distribution update is byte-for-byte equivalent to the serial path.

    With *confirm_episodes* > 0 a new champion must first beat the old one on
    that many further episodes (:func:`_confirm_champion`).  The distribution
    update is not affected.
    """
    budget = budget or RunBudget()
    pop_size = policy.population_size
    eval_episodes = getattr(policy, "_eval_episodes", 1)
    _restore_champion_reward(policy, budget)
    best_reward = policy.champion_reward
    greedy_sims: list[GreedySimResult] = []
    retention = SimRetention(None if budget.active else MAX_BULK_SIMS)
    full_episode_time_s = env.get_episode_time_limit()
    baseline_len = _BaselineLength(budget.baseline_s or full_episode_time_s)
    no_improve_streak = 0
    early_stopped = False
    early_stop_sim = None
    parallel_label = f" parallel n_workers={evaluator.n_workers}" if evaluator else ""

    logger.info(
        "[CMA-ES]%s population_size=%d, eval_episodes=%d, total episodes = %d × %d × %d = %d",
        parallel_label,
        pop_size,
        eval_episodes,
        n_generations,
        pop_size,
        eval_episodes,
        n_generations * pop_size * eval_episodes,
    )

    try:
        best_info_logged: dict = {}
        _stats_best[0] = None
        for gen in range(budget.done + 1, n_generations + 1):
            if budget.exhausted(gen - 1):
                break
            scaled_t = (
                _scaled_episode_time(gen, n_generations, full_episode_time_s)
                if full_episode_time_s is not None
                else None
            )
            if scaled_t is not None:
                env.set_episode_time_limit(scaled_t)
                length_changed = baseline_len.stale(scaled_t)
                if length_changed and episode_seed_base is None and math.isfinite(policy.champion_reward):
                    best_reward = _rescore_champion(
                        env,
                        policy,
                        eval_episodes,
                        evaluator=evaluator,
                        episode_time_limit_s=scaled_t,
                        warmup_action=warmup_action,
                        warmup_steps=warmup_steps,
                        live_monitor=live_monitor,
                    )
            offspring = policy.sample_population()
            seed = None if episode_seed_base is None else _generation_seed(episode_seed_base, gen)
            individuals = _with_champion(policy, offspring, seed)
            n_ranked = len(offspring)
            ep_last: EpisodeResult | None = None
            last_info: dict = {}
            last_trace: RunTrace | None = None
            # Track the replay for the best individual seen this generation.
            # Each candidate save overwrites the candidate file; we save
            # before the next env.reset() discards the current episode's replay.
            _gen_candidate: str | None = None
            _gen_candidate_reward: float = policy.champion_reward

            if evaluator is not None:
                # Workers each ran their episodes in their own SC2 binaries,
                # so the main process's env did not produce the replay file
                # for any individual.  Skip candidate-replay saving on the
                # parallel path; champion replays from the (separate) eval
                # run are still available via `python main.py --eval`.
                eval_batch: EvaluatorBatch = _evaluate_with_evaluator(
                    evaluator,
                    individuals,
                    eval_episodes,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    episode_time_limit_s=scaled_t,
                    episode_seed=seed,
                    n_ranked=n_ranked,
                )
                rewards = eval_batch.rewards
                total_steps = eval_batch.total_steps
                last_info = eval_batch.info
                last_trace = eval_batch.trace
            else:
                rewards = []
                total_steps = 0
                for individual in individuals:
                    ep_rewards: list[float] = []
                    for episode in range(eval_episodes):
                        if seed is not None:
                            env.set_episode_seed(seed, episode)
                        obs, reset_info = env.reset()
                        ep: EpisodeResult = _run_episode(
                            env,
                            individual,
                            obs,
                            warmup_action=warmup_action,
                            warmup_steps=warmup_steps,
                            reset_info=reset_info,
                            live_monitor=live_monitor,
                        )
                        ep_rewards.append(ep.reward)
                        total_steps += ep.total_steps
                        ep_last = ep
                    ind_avg = sum(ep_rewards) / len(ep_rewards)
                    rewards.append(ind_avg)
                    # With shared seeds the record's info and trace are those of
                    # the individual whose reward it holds, never an appended
                    # champion's.
                    # A game with episode_metrics shows them next to the reward, so
                    # they must come from the individual that earned it.
                    legacy = seed is None and not (ep_last and "episode_metrics" in ep_last.info)
                    described = legacy or (len(rewards) <= n_ranked and ind_avg >= max(rewards))
                    if ep_last is not None and described:
                        last_info = ep_last.info
                        last_trace = ep_last.trace
                    # Save replay for this individual if it beats the current best
                    # candidate.  Must happen before the next env.reset().  Not with
                    # shared seeds: SC2 records no replay of a quickloaded game.
                    if seed is None and ind_avg > _gen_candidate_reward:
                        _discard_candidate_replay(_gen_candidate)
                        _gen_candidate = _save_candidate_replay(env, weights_file)
                        _gen_candidate_reward = ind_avg

            if seed is not None:
                rewards = _split_champion_reward(policy, rewards, individuals, len(offspring))
            held = (getattr(policy, "_champion", None), policy.champion_reward)
            improved = policy.update_distribution(rewards)
            if improved and confirm_episodes:
                improved, confirm_steps = _confirm_champion(
                    env,
                    policy,
                    *held,
                    confirm_episodes=confirm_episodes,
                    seed=None if episode_seed_base is None else _confirm_seed(episode_seed_base, gen),
                    evaluator=evaluator,
                    episode_time_limit_s=scaled_t,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    live_monitor=live_monitor,
                )
                total_steps += confirm_steps
            gen_best = max(rewards)
            if confirm_episodes and seed is None and math.isfinite(policy.champion_reward):
                # An unconfirmed score must not come back as the bar on resume.
                best_reward = policy.champion_reward
            elif gen_best > best_reward:
                best_reward = gen_best
            save_mean = getattr(policy, "save_mean", None)
            if save_mean is not None:
                save_mean(_mean_weights_path(weights_file))
            if improved:
                policy.save(weights_file)
                policy.save_trainer_state(_trainer_state_path(weights_file))
                _finalize_candidate_replay(_gen_candidate, weights_file)
                _gen_candidate = None
                verdict = f"NEW BEST champion  reward={policy.champion_reward:+.1f}  sigma={policy.sigma:.4f}"
                logger.info("  >> %s", verdict)
                _log_new_best_details(last_info, best_info_logged)
                best_info_logged = last_info
                _stats_best[0] = last_info
            else:
                _discard_candidate_replay(_gen_candidate)
                verdict = (
                    f"no improvement  gen_best={gen_best:+.1f}"
                    f"  champion={policy.champion_reward:+.1f}"
                    f"  sigma={policy.sigma:.4f}"
                )
                logger.debug("  >> %s", verdict)
            if log_stats_every_n_sims > 0 and gen % log_stats_every_n_sims == 0:
                _log_periodic_stats(last_info, gen)

            if self_play_manager is not None:
                _new_opp = self_play_manager.step(policy, improved)
                if _new_opp is not None:
                    env.set_opponent_policy(_new_opp)

            greedy_sims.append(
                GreedySimResult(
                    sim=gen,
                    reward=gen_best,
                    improved=improved,
                    throttle_counts=[0, 0, 0],
                    total_steps=total_steps,
                    trace=last_trace,
                    canonical_score=last_trace.canonical_score if last_trace else None,
                    weights=_sim_weights(policy.to_cfg()),
                    final_track_progress=last_info.get("track_progress", 0.0),
                    laps_completed=last_info.get("laps_completed", 0),
                    termination_reason=last_info.get("termination_reason"),
                    finish_time_s=_finish_time_from_info(last_info),
                    mean_abs_lateral_offset=last_info.get("mean_abs_lateral_offset"),
                    reward_components=last_info.get("episode_reward_components"),
                    game_extras=_with_champion_score(_game_extras_from_info(last_info, improved), policy, seed),
                )
            )
            retention.add(greedy_sims[-1])
            budget.tick(
                gen,
                best_reward,
                target=n_generations,
                baseline_s=baseline_len.length,
                save=partial(_save_resume_state, policy, weights_file),
                mutation_scale=getattr(policy, "mutation_scale", None),
            )
            no_improve_streak = 0 if improved else no_improve_streak + 1
            if patience > 0 and no_improve_streak >= patience:
                logger.info(
                    "Early stopping: no improvement in last %d gens (best=%.1f). Stopping at gen %d/%d.",
                    patience,
                    best_reward,
                    gen,
                    n_generations,
                )
                early_stopped = True
                early_stop_sim = gen
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted.")

    return GreedyLoopResult(
        policy=policy,
        best_reward=best_reward,
        greedy_sims=greedy_sims,
        early_stopped=early_stopped,
        early_stop_sim=early_stop_sim,
    )


def _greedy_loop_q_learning(
    env,
    policy: BasePolicy,
    n_episodes: int,
    weights_file: str,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
    patience: int = 0,
    log_stats_every_n_sims: int = 0,
    self_play_manager: Any = None,
    budget: RunBudget | None = None,
) -> GreedyLoopResult:
    """Q-learning greedy loop for epsilon_greedy and ucb_q policy types."""
    budget = budget or RunBudget()
    best_reward = budget.best_reward
    greedy_sims: list[GreedySimResult] = []
    retention = SimRetention(None if budget.active else MAX_BULK_SIMS)
    full_episode_time_s = env.get_episode_time_limit()
    baseline_len = _BaselineLength(budget.baseline_s or full_episode_time_s)
    no_improve_streak = 0
    early_stopped = False
    early_stop_sim = None

    try:
        best_info_logged: dict = {}
        _stats_best[0] = None
        for episode in range(budget.done + 1, n_episodes + 1):
            if budget.exhausted(episode - 1):
                break
            if full_episode_time_s is not None:
                episode_t = _scaled_episode_time(episode, n_episodes, full_episode_time_s)
                env.set_episode_time_limit(episode_t)
                if baseline_len.stale(episode_t) and math.isfinite(best_reward):
                    # The learner updates online, so there is no frozen incumbent
                    # to re-score: drop the stale baseline instead (zero extra episodes).
                    logger.info("  [ramp] episode length changed -- best-reward baseline reset.")
                    best_reward = float("-inf")
            obs, reset_info = env.reset()
            ep: EpisodeResult = _run_episode(
                env,
                policy,
                obs,
                warmup_action=warmup_action,
                warmup_steps=warmup_steps,
                reset_info=reset_info,
                live_monitor=live_monitor,
            )
            policy.on_episode_end()

            improved = ep.reward > best_reward
            cfg = policy.to_cfg()
            if improved:
                prev_best = best_reward
                best_reward = ep.reward
                policy.save(weights_file)
                policy.save_trainer_state(_trainer_state_path(weights_file))
                _try_save_replay(env, weights_file)
                verdict = f"NEW BEST  {ep.reward:+.1f}  (was {prev_best:+.1f})"
                logger.info(
                    "  >> %s  [states visited: %s]",
                    verdict,
                    cfg.get("n_states_visited", "?"),
                )
                _log_new_best_details(ep.info, best_info_logged)
                best_info_logged = ep.info
                _stats_best[0] = ep.info
            else:
                verdict = f"no improvement  r={ep.reward:+.1f}  best={best_reward:+.1f}"
                logger.debug(
                    "  >> %s  [states visited: %s]",
                    verdict,
                    cfg.get("n_states_visited", "?"),
                )
            if log_stats_every_n_sims > 0 and episode % log_stats_every_n_sims == 0:
                _log_periodic_stats(ep.info, episode)

            if self_play_manager is not None:
                _new_opp = self_play_manager.step(policy, improved)
                if _new_opp is not None:
                    env.set_opponent_policy(_new_opp)

            greedy_sims.append(
                GreedySimResult(
                    sim=episode,
                    reward=ep.reward,
                    improved=improved,
                    throttle_counts=list(ep.throttle_counts),
                    total_steps=ep.total_steps,
                    trace=ep.trace,
                    canonical_score=ep.trace.canonical_score if ep.trace else None,
                    weights=_sim_weights(cfg),
                    final_track_progress=ep.info.get("track_progress", 0.0),
                    laps_completed=ep.info.get("laps_completed", 0),
                    termination_reason=ep.info.get("termination_reason"),
                    finish_time_s=_finish_time_from_info(ep.info),
                    mean_abs_lateral_offset=ep.info.get("mean_abs_lateral_offset"),
                    reward_components=ep.info.get("episode_reward_components"),
                    game_extras=_game_extras_from_info(ep.info, improved),
                )
            )
            retention.add(greedy_sims[-1])
            # The learner itself is the state to resume, so save all of it (not only on a new best).
            budget.tick(
                episode,
                best_reward,
                target=n_episodes,
                baseline_s=baseline_len.length,
                save=partial(_save_resume_state, policy, resume_weights_path(weights_file), weights=True),
            )
            no_improve_streak = 0 if improved else no_improve_streak + 1
            if patience > 0 and no_improve_streak >= patience:
                logger.info(
                    "Early stopping: no improvement in last %d episodes (best=%.1f). Stopping at episode %d/%d.",
                    patience,
                    best_reward,
                    episode,
                    n_episodes,
                )
                early_stopped = True
                early_stop_sim = episode
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted.")

    return GreedyLoopResult(
        policy=policy,
        best_reward=best_reward,
        greedy_sims=greedy_sims,
        early_stopped=early_stopped,
        early_stop_sim=early_stop_sim,
    )


def _greedy_loop_genetic(
    env,
    policy: GeneticPolicy,
    n_generations: int,
    weights_file: str,
    warmup_action: np.ndarray | None = None,
    warmup_steps: int = 0,
    live_monitor: Any = None,
    patience: int = 0,
    adaptive_mutation: bool = True,
    evaluator: Any = None,
    log_stats_every_n_sims: int = 0,
    self_play_manager: Any = None,
    budget: RunBudget | None = None,
    episode_seed_base: int | None = None,
    confirm_episodes: int = 0,
) -> GreedyLoopResult:
    """Genetic algorithm loop: N_pop episodes per generation.

    When *evaluator* is a :class:`framework.parallel_eval.ParallelEvaluator`,
    the per-individual evaluation is dispatched to N worker processes
    (issue #229).  The remaining single-process step (selection +
    breeding via ``evaluate_and_evolve``) is unchanged.

    With shared episode seeds (*episode_seed_base*) *adaptive_mutation* is
    ignored.  Otherwise, when *adaptive_mutation* is True, the population's mutation scale is
    adjusted every ``ADAPT_WINDOW`` generations using a 1/5 success rule
    (same heuristic as the hill-climbing loop): if the champion improved in
    more than 1/5 of the recent window, scale up; if less, scale down.

    With *confirm_episodes* > 0 a new champion must first beat the old one on
    that many further episodes (:func:`_confirm_champion`).  Selection and
    breeding are not affected.
    """
    budget = budget or RunBudget()
    if adaptive_mutation and episode_seed_base is not None:
        # "Improved" then means beating the champion on one generation's
        # episodes, which noise alone does most generations: the 1/5 rule
        # would push mutation_scale to its cap.
        adaptive_mutation = False
        logger.info("[Genetic] common_episode_seeds is on: adaptive_mutation off, mutation_scale stays fixed.")
    ADAPT_WINDOW = 10
    ADAPT_UP = 1.2
    ADAPT_DOWN = 0.85
    SCALE_MIN = 0.001
    SCALE_MAX = 2.0
    improvement_history: deque[bool] = deque(maxlen=ADAPT_WINDOW)

    pop_size = len(policy.population)
    eval_episodes = getattr(policy, "_eval_episodes", 1)
    _restore_champion_reward(policy, budget)
    if budget.mutation_scale:
        policy.mutation_scale = budget.mutation_scale
    best_reward = policy.champion_reward
    greedy_sims: list[GreedySimResult] = []
    retention = SimRetention(None if budget.active else MAX_BULK_SIMS)
    full_episode_time_s = env.get_episode_time_limit()
    baseline_len = _BaselineLength(budget.baseline_s or full_episode_time_s)
    no_improve_streak = 0
    early_stopped = False
    early_stop_sim = None

    logger.info(
        "[Genetic] population_size=%d, eval_episodes=%d, total episodes = %d × %d × %d = %d",
        pop_size,
        eval_episodes,
        n_generations,
        pop_size,
        eval_episodes,
        n_generations * pop_size * eval_episodes,
    )
    if full_episode_time_s is None:
        logger.info("[Genetic] environment has no adjustable episode time limit; skipping per-generation time scaling.")

    try:
        best_info_logged: dict = {}
        _stats_best[0] = None
        for gen in range(budget.done + 1, n_generations + 1):
            if budget.exhausted(gen - 1):
                break
            scaled_t = (
                _scaled_episode_time(gen, n_generations, full_episode_time_s)
                if full_episode_time_s is not None
                else None
            )
            if scaled_t is not None:
                env.set_episode_time_limit(scaled_t)
                length_changed = baseline_len.stale(scaled_t)
                if length_changed and episode_seed_base is None and math.isfinite(policy.champion_reward):
                    best_reward = _rescore_champion(
                        env,
                        policy,
                        eval_episodes,
                        evaluator=evaluator,
                        episode_time_limit_s=scaled_t,
                        warmup_action=warmup_action,
                        warmup_steps=warmup_steps,
                        live_monitor=live_monitor,
                    )
            ep_last: EpisodeResult | None = None
            last_info: dict = {}
            last_trace: RunTrace | None = None
            seed = None if episode_seed_base is None else _generation_seed(episode_seed_base, gen)
            individuals = _with_champion(policy, policy.population, seed)
            n_ranked = len(policy.population)
            # Track the replay for the best individual seen this generation.
            _gen_candidate: str | None = None
            _gen_candidate_reward: float = policy.champion_reward

            if evaluator is not None:
                # See parallel-path note in _greedy_loop_cmaes — replay saving
                # is bypassed when episodes run in worker SC2 binaries.
                eval_batch: EvaluatorBatch = _evaluate_with_evaluator(
                    evaluator,
                    individuals,
                    eval_episodes,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    episode_time_limit_s=scaled_t,
                    episode_seed=seed,
                    n_ranked=n_ranked,
                )
                rewards = eval_batch.rewards
                total_steps = eval_batch.total_steps
                last_info = eval_batch.info
                last_trace = eval_batch.trace
            else:
                rewards = []
                total_steps = 0
                for individual in individuals:
                    ep_rewards: list[float] = []
                    for episode in range(eval_episodes):
                        if seed is not None:
                            env.set_episode_seed(seed, episode)
                        obs, reset_info = env.reset()
                        ep: EpisodeResult = _run_episode(
                            env,
                            individual,
                            obs,
                            warmup_action=warmup_action,
                            warmup_steps=warmup_steps,
                            reset_info=reset_info,
                            live_monitor=live_monitor,
                        )
                        ep_rewards.append(ep.reward)
                        total_steps += ep.total_steps
                        ep_last = ep
                    ind_avg = sum(ep_rewards) / len(ep_rewards)
                    rewards.append(ind_avg)
                    # With shared seeds the record's info and trace are those of
                    # the individual whose reward it holds, never an appended
                    # champion's.
                    # A game with episode_metrics shows them next to the reward, so
                    # they must come from the individual that earned it.
                    legacy = seed is None and not (ep_last and "episode_metrics" in ep_last.info)
                    described = legacy or (len(rewards) <= n_ranked and ind_avg >= max(rewards))
                    if ep_last is not None and described:
                        last_info = ep_last.info
                        last_trace = ep_last.trace
                    # Save replay for this individual if it beats the current best
                    # candidate.  Must happen before the next env.reset().  Not with
                    # shared seeds: SC2 records no replay of a quickloaded game.
                    if seed is None and ind_avg > _gen_candidate_reward:
                        _discard_candidate_replay(_gen_candidate)
                        _gen_candidate = _save_candidate_replay(env, weights_file)
                        _gen_candidate_reward = ind_avg

            if seed is not None:
                rewards = _split_champion_reward(policy, rewards, individuals, len(policy.population))
            held = (getattr(policy, "_champion", None), policy.champion_reward)
            improved = policy.evaluate_and_evolve(rewards)
            if improved and confirm_episodes:
                improved, confirm_steps = _confirm_champion(
                    env,
                    policy,
                    *held,
                    confirm_episodes=confirm_episodes,
                    seed=None if episode_seed_base is None else _confirm_seed(episode_seed_base, gen),
                    evaluator=evaluator,
                    episode_time_limit_s=scaled_t,
                    warmup_action=warmup_action,
                    warmup_steps=warmup_steps,
                    live_monitor=live_monitor,
                )
                total_steps += confirm_steps
            gen_best = max(rewards)
            if confirm_episodes and seed is None and math.isfinite(policy.champion_reward):
                # An unconfirmed score must not come back as the bar on resume.
                best_reward = policy.champion_reward
            elif gen_best > best_reward:
                best_reward = gen_best
            if improved:
                policy.save(weights_file)
                policy.save_trainer_state(_trainer_state_path(weights_file))
                _finalize_candidate_replay(_gen_candidate, weights_file)
                _gen_candidate = None
                verdict = f"NEW BEST champion  reward={policy.champion_reward:+.1f}"
                logger.info("  >> %s", verdict)
                _log_new_best_details(last_info, best_info_logged)
                best_info_logged = last_info
                _stats_best[0] = last_info
            else:
                _discard_candidate_replay(_gen_candidate)
                verdict = f"no improvement  gen_best={gen_best:+.1f}  champion={policy.champion_reward:+.1f}"
                logger.debug("  >> %s", verdict)
            if log_stats_every_n_sims > 0 and gen % log_stats_every_n_sims == 0:
                _log_periodic_stats(last_info, gen)

            if self_play_manager is not None:
                _new_opp = self_play_manager.step(policy, improved)
                if _new_opp is not None:
                    env.set_opponent_policy(_new_opp)

            # --- adaptive mutation (1/5 success rule over recent window) ---
            improvement_history.append(improved)
            if adaptive_mutation and len(improvement_history) == ADAPT_WINDOW and gen % ADAPT_WINDOW == 0:
                p = sum(improvement_history) / ADAPT_WINDOW
                prev_scale = policy.mutation_scale
                if p > 1 / 5:
                    new_scale = min(prev_scale * ADAPT_UP, SCALE_MAX)
                elif p < 1 / 5:
                    new_scale = max(prev_scale * ADAPT_DOWN, SCALE_MIN)
                else:
                    new_scale = prev_scale
                if new_scale != prev_scale:
                    logger.info(
                        "  [adaptive] mutation_scale %.4f → %.4f  (success_rate=%.2f)",
                        prev_scale,
                        new_scale,
                        p,
                    )
                    policy.mutation_scale = new_scale

            greedy_sims.append(
                GreedySimResult(
                    sim=gen,
                    reward=gen_best,
                    improved=improved,
                    throttle_counts=[0, 0, 0],
                    total_steps=total_steps,
                    trace=last_trace,
                    canonical_score=last_trace.canonical_score if last_trace else None,
                    weights=_sim_weights(policy.to_cfg()),
                    mutation_scale=policy.mutation_scale,
                    final_track_progress=last_info.get("track_progress", 0.0),
                    laps_completed=last_info.get("laps_completed", 0),
                    termination_reason=last_info.get("termination_reason"),
                    finish_time_s=_finish_time_from_info(last_info),
                    mean_abs_lateral_offset=last_info.get("mean_abs_lateral_offset"),
                    reward_components=last_info.get("episode_reward_components"),
                    game_extras=_with_champion_score(_game_extras_from_info(last_info, improved), policy, seed),
                )
            )
            retention.add(greedy_sims[-1])
            budget.tick(
                gen,
                best_reward,
                target=n_generations,
                baseline_s=baseline_len.length,
                save=partial(_save_resume_state, policy, weights_file),
                mutation_scale=getattr(policy, "mutation_scale", None),
            )
            no_improve_streak = 0 if improved else no_improve_streak + 1
            if patience > 0 and no_improve_streak >= patience:
                logger.info(
                    "Early stopping: no improvement in last %d gens (best=%.1f). Stopping at gen %d/%d.",
                    patience,
                    best_reward,
                    gen,
                    n_generations,
                )
                early_stopped = True
                early_stop_sim = gen
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted.")

    return GreedyLoopResult(
        policy=policy,
        best_reward=best_reward,
        greedy_sims=greedy_sims,
        early_stopped=early_stopped,
        early_stop_sim=early_stop_sim,
    )


# ---------------------------------------------------------------------------
# Intra-run parallel evaluation helpers (issue #229)
# ---------------------------------------------------------------------------

# loop_kind values that support parallel intra-run evaluation today.
# The `loop_kind` comes from the SC2 adapter's `loop_dispatch` table
# (games/sc2/adapter.py): `sc2_genetic` → "genetic"; `sc2_cmaes`,
# `sc2_lstm`, `sc2_cnn` all → "cmaes".  All four advertised SC2
# population policies route through one of these two strings, so the
# user-facing claim in CLAUDE.md / CHANGELOG ("sc2_genetic, sc2_cmaes,
# sc2_lstm, sc2_cnn") matches what this set accepts.  See
# tests/test_parallel_eval.py::test_accepts_all_advertised_sc2_policy_types
# for the regression guard.
_PARALLEL_EVAL_LOOPS: frozenset[str] = frozenset({"genetic", "cmaes"})


def _maybe_build_evaluator(
    *,
    n_workers: int,
    policy_type: str,
    loop_kind: str | None,
    policy: Any,
    make_env_fn: Callable[[], Any],
    training_params: dict,
    in_game_episode_s: float,
) -> Any:
    """Build a ParallelEvaluator if n_workers > 1 and the policy is compatible.

    Returns None when running serially.  Raises ValueError up front for
    non-population policies so we fail before spawning any SC2 binaries.
    """
    if n_workers <= 1:
        return None
    if loop_kind not in _PARALLEL_EVAL_LOOPS:
        raise ValueError(
            f"n_workers={n_workers} requires a population-based policy "
            f"(genetic / cmaes loop dispatch); got policy_type={policy_type!r}. "
            f"Set n_workers=1 or switch policy."
        )
    pop_size = getattr(policy, "population_size", None)
    if pop_size is None:
        # GeneticPolicy duck type — read population length.
        pop = getattr(policy, "population", None)
        pop_size = len(pop) if pop is not None else None
    if pop_size is not None and n_workers > pop_size:
        logger.warning(
            "[parallel_eval] n_workers=%d > population_size=%d; capping at %d",
            n_workers,
            pop_size,
            pop_size,
        )
        n_workers = pop_size

    from framework.parallel_eval import ParallelEvaluator

    template_policy = _select_template_policy(policy)
    return ParallelEvaluator(
        n_workers=n_workers,
        make_env_fn=make_env_fn,
        template_policy=template_policy,
        worker_start_stagger_s=float(training_params.get("worker_start_stagger_s", 5.0)),
        worker_warmup_timeout_s=float(training_params.get("worker_warmup_timeout_s", 90.0)),
        per_episode_timeout_s=float(in_game_episode_s),
        base_seed=int(training_params.get("worker_base_seed", 0)),
    )


def _select_template_policy(policy: Any) -> Any:
    """Pick a picklable template policy from the population container.

    GeneticPolicy stores individuals in ``policy.population``.  CMA-ES /
    LSTM ES wrappers expose ``policy._template`` (or have it implicitly
    via :meth:`sample_population`); we probe both.
    """
    if hasattr(policy, "_template"):
        return policy._template
    pop = getattr(policy, "population", None)
    if pop:
        return pop[0]
    raise RuntimeError(
        f"Cannot select template policy from {type(policy).__name__}; "
        f"no .population or ._template available. "
        f"(Note: sampling from .sample_population() would advance internal "
        f"state, so it's not used as a fallback.)"
    )


def _resolve_episode_seed_base(
    env: Any, training_params: dict, loop_type: str, policy_type: str, game_name: str
) -> int | None:
    """``episode_seed_base`` when ``common_episode_seeds`` is on, else None.

    Raises ``ValueError`` for anything that cannot replay episodes.  This has
    to happen here, on the main env: a worker that raises dies, and the parent
    then waits for results that never come.
    """
    if not training_params.get("common_episode_seeds"):
        return None
    if loop_type not in _PARALLEL_EVAL_LOOPS or not hasattr(env, "set_episode_seed"):
        raise ValueError(
            "common_episode_seeds needs a genetic / cmaes policy and an env with set_episode_seed() "
            f"(SC2 minigames, CarRacing); got policy_type={policy_type!r} on game={game_name!r}."
        )
    check = getattr(env, "check_episode_seed_support", None)
    if check is not None:
        check()
    return int(training_params.get("episode_seed_base", 0))


def _resolve_confirm_episodes(training_params: dict, loop_type: str, policy_type: str) -> int:
    """``champion_confirm_episodes`` (0 = off), rejected for loops that would ignore it."""
    episodes = int(training_params.get("champion_confirm_episodes", 0) or 0)
    if episodes < 0:
        raise ValueError(f"champion_confirm_episodes must be >= 0, got {episodes}")
    if episodes and loop_type not in _PARALLEL_EVAL_LOOPS:
        raise ValueError(f"champion_confirm_episodes needs a genetic / cmaes policy; got policy_type={policy_type!r}.")
    return episodes


# ---------------------------------------------------------------------------
# Top-level train_rl
# ---------------------------------------------------------------------------


def train_rl(
    game: GameSpec,
    config: RunConfig,
    *,
    probe: ProbeSpec | None = None,
    warmup: WarmupSpec | None = None,
    no_interrupt: bool = False,
    re_initialize: bool = False,
) -> ExperimentData:
    """
    Train a policy via the selected algorithm.

    Parameters
    ----------
    game : GameSpec
        Game/track binding (env factory, obs spec, etc.).
    config : RunConfig
        Algorithm-level settings (n_sims, mutation_scale, policy_type, etc.).
    probe : ProbeSpec | None
        Probe + cold-start config.  None skips both phases.
    warmup : WarmupSpec | None
        Forced-action warmup at episode start.  None skips warmup.
    """

    # ── unpack bundles into local scalars for internal helpers ────────────────────
    experiment_name = game.experiment_name
    make_env_fn = game.make_env_fn
    obs_spec = game.obs_spec
    head_names = game.head_names
    discrete_actions = game.discrete_actions
    weights_file = game.weights_file
    reward_config_file = game.reward_config_file
    save_results_fn = game.save_results_fn
    track = game.track
    game_name = game.game_name
    io_encoding = getattr(game, "io_encoding", None)  # optional: stand-in specs lack it
    before_first_write = getattr(game, "before_first_write", None)
    warm_start = getattr(game, "warm_start", None)
    former_obs_scales = getattr(game, "former_obs_scales", None)

    speed = config.speed
    n_sims = config.n_sims
    in_game_episode_s = config.in_game_episode_s
    mutation_scale = config.mutation_scale
    mutation_share = config.mutation_share
    adaptive_mutation = config.adaptive_mutation
    patience = config.patience
    policy_type = config.policy_type
    policy_params = dict(config.policy_params)
    training_params = config.training_params

    if probe is not None:
        probe_actions = probe.actions
        probe_in_game_s = probe.probe_in_game_s
        cold_start_restarts = probe.cold_start_restarts
        cold_start_sims = probe.cold_start_sims
    else:
        probe_actions = []
        probe_in_game_s = 0.0
        cold_start_restarts = 0
        cold_start_sims = 0

    if warmup is not None:
        warmup_action = warmup.action
        warmup_steps = warmup.steps
    else:
        warmup_action = None
        warmup_steps = 0

    policy_params = policy_params or {}
    probe_actions = probe_actions or []
    t_start = datetime.datetime.now()

    cold_start = (
        warm_start is None
        and (not os.path.exists(weights_file) or re_initialize)
        and policy_type == "hill_climbing"
        and len(probe_actions) > 0
    )

    # Fail fast on an unknown / game-incompatible policy_type or a mistyped
    # policy_params key *before* connecting to the game (which can be slow,
    # e.g. launching an SC2 binary).  The cold-start path always builds a
    # hill_climbing WeightedLinearPolicy (TMNF-only, always compatible), so it
    # needs no pre-flight check.
    if not cold_start:
        _preflight_cls = _resolve_policy_class(policy_type)
        _assert_policy_compatible(_preflight_cls, policy_type, game_name)
        _preflight_cls._validate_params(policy_params)

    if cold_start and any(policy_params.get(k) for k in LINEAR_OUTPUT_KEYS):
        raise ValueError(f"policy_params {list(LINEAR_OUTPUT_KEYS)} are not applied by the probe/cold-start phase")

    check_training_seed(game_name, policy_params)
    # With re_initialize the saved policy is moved aside, but only once everything that can
    # refuse the run has passed: start_over() below, called just before the first write.
    starting_over = (
        re_initialize
        and bool(weights_file)
        and starts_over(
            weights_file,
            io_encoding=io_encoding,
            resumes_checkpoint=not cold_start and _preflight_cls.LOOP_TYPE == "sb3",
        )
    )
    # A policy that is continued keeps its scales; one that starts over gets the current ones.
    # A warm start takes the behaviours its weights were trained with.
    if warm_start is not None:
        obs_spec = recorded_behaviours(warm_start.weights_file, obs_spec)
    elif not starting_over:
        obs_spec = obs_spec_as_trained(weights_file, obs_spec, former_obs_scales)
    env_factory_for = getattr(game, "env_factory_for", None)
    if env_factory_for is not None and obs_spec.behaviours != game.obs_spec.behaviours:
        make_env_fn = env_factory_for(obs_spec)
    if starting_over:
        check_movable(weights_file)  # refuse now, not after the probe runs
    elif warm_start is None:
        check_or_record_obs_fingerprint(weights_file, obs_spec, re_initialize=re_initialize, io_encoding=io_encoding)
    if warm_start is not None:  # checked where they are; the folder is not touched yet
        check_or_record_obs_fingerprint(warm_start.weights_file, obs_spec, io_encoding=io_encoding)
    move_pending = starting_over
    install_pending = warm_start is not None
    # Under a run budget, a framework run with nothing saved does not count on from a leftover
    # record (SB3 sees to its own).  Decided here: the cold start below writes weights.
    record_path = os.environ.get(PROGRESS_ENV)
    leftover_pending = False
    if record_path and weights_file and not starting_over and (cold_start or _preflight_cls.LOOP_TYPE != "sb3"):
        own_record = os.path.join(os.path.dirname(weights_file), "run_progress.json")
        leftover_pending = os.path.realpath(record_path) == os.path.realpath(own_record) and orphaned_progress(
            weights_file
        )
    fresh_budget = starting_over or leftover_pending

    def _hold_env(held: bool) -> None:
        hold = getattr(env, "hold_saved_artifacts", None)  # a BaseGameEnv has it
        if hold is not None:
            hold(held)

    def start_over(policy: Any = None) -> None:
        """The one place every entry point moves the old policy into ``discarded/``."""
        nonlocal move_pending, leftover_pending, install_pending, before_first_write
        if before_first_write is not None:  # everything that can refuse the run has passed
            commit, before_first_write = before_first_write, None
            commit()
        if leftover_pending:
            leftover_pending = False
            moved = discard_sb3_leftovers(weights_file)
            _hold_env(False)
            logger.warning("Starting without a saved policy: the records of an earlier run moved to %s", moved)
        if install_pending and warm_start is not None:
            install_pending = False
            if move_pending:
                move_pending = False
                moved = discard_saved_policy(weights_file)
                _hold_env(False)
                if moved:
                    logger.warning(
                        "BC warm start: the saved policy of %s was moved to %s (restore with --restore-discarded %s)",
                        os.path.dirname(weights_file),
                        moved,
                        os.path.basename(moved),
                    )
            warm_start.install()
        if not move_pending:
            return
        move_pending = False
        check_or_record_obs_fingerprint(
            weights_file, obs_spec, re_initialize=True, io_encoding=io_encoding, resumes_checkpoint=False
        )
        _hold_env(False)
        # A linear policy holds its first weights back while the old file is still there.
        if isinstance(policy, WeightedLinearPolicy) and not os.path.exists(weights_file):
            policy.save(weights_file)

    if cold_start and not no_interrupt:
        input("\n  [PROBE PHASE]  Press Enter to connect and start probe runs...")

    logger.info("Connecting to game...")
    env = make_env_fn()
    if move_pending or leftover_pending:
        _hold_env(True)  # until start_over() has moved the old files
    live_monitor = make_live_monitor(training_params, obs_spec)

    probe_results: list[ProbeResult] = []
    cold_start_data: list[ColdStartRestartResult] = []
    probe_best = None
    t_after_probe = t_after_cold = None

    if cold_start:
        probe_phase: ProbePhaseResult = _run_probes(
            env,
            probe_actions,
            probe_in_game_s,
            speed,
            warmup_action=warmup_action,
            warmup_steps=warmup_steps,
            live_monitor=live_monitor,
        )
        probe_best = probe_phase.floor_reward
        probe_results = probe_phase.probe_results
        t_after_probe = datetime.datetime.now()

        if not no_interrupt:
            input("\n  [COLD-START SEARCH]  Press Enter to start random-restart search...")
        time.sleep(1)
        start_over()
        cold: ColdStartPhaseResult = _cold_start_search(
            env,
            obs_spec,
            head_names,
            probe_best,
            weights_file,
            mutation_scale,
            mutation_share=mutation_share,
            n_restarts=cold_start_restarts,
            sims_per_restart=cold_start_sims,
            warmup_action=warmup_action,
            warmup_steps=warmup_steps,
            live_monitor=live_monitor,
        )
        best_policy = cold.policy
        best_reward = cold.best_reward
        cold_start_data = cold.restart_results
        t_after_cold = datetime.datetime.now()
    else:
        load_from = weights_file
        if RunBudget.from_env().active and _preflight_cls.LOOP_TYPE == "q_learning":
            if not re_initialize and os.path.exists(resume_weights_path(weights_file)):
                load_from = resume_weights_path(weights_file)
        if warm_start is not None:
            load_from = warm_start.weights_file
        best_policy = _make_policy(
            policy_type=policy_type,
            obs_spec=obs_spec,
            head_names=head_names,
            discrete_actions=discrete_actions,
            weights_file=load_from,
            policy_params={
                **policy_params,
                "_mutation_scale_fallback": mutation_scale,
                **({"_start_over": True} if starting_over else {}),
            },
            re_initialize=re_initialize and warm_start is None,  # the warm-start weights are loaded
            game_name=game_name,
        )
        if io_encoding is not None and hasattr(best_policy, "io_encoding"):
            best_policy.io_encoding = io_encoding  # SB3: checked on warm start
        if former_obs_scales and hasattr(best_policy, "former_obs_scales"):
            best_policy.former_obs_scales = former_obs_scales  # the same, for a source without a record
        best_reward = float("-inf")

    logger.info(
        "=== Training — %d sims, speed=%sx, episode=%ss in-game ===",
        n_sims,
        speed,
        in_game_episode_s,
    )
    logger.info(
        "    policy_type=%s  mutation_scale=%s  weights → %s",
        policy_type,
        mutation_scale,
        weights_file,
    )

    if not no_interrupt:
        input("\n  [GREEDY PHASE]  Press Enter to start optimisation...\n")
    time.sleep(1)
    t_greedy_start = datetime.datetime.now()

    kw = dict(
        warmup_action=warmup_action,
        warmup_steps=warmup_steps,
        live_monitor=live_monitor,
    )
    log_stats_every_n_sims = int(training_params.get("log_stats_every_n_sims", 10) or 0)

    loop_type = best_policy.LOOP_TYPE

    # Starting over: the old progress record is about to be moved aside, so do not count on from it.
    budget = RunBudget.from_env(fresh=fresh_budget)
    if budget.active and budget.done:
        logger.info("Continuing from iteration %d (best reward %+.1f)", budget.done, budget.best_reward)

    # ── self-play opponent wiring ─────────────────────────────────────────────
    # When the env supports self-play (e.g. SC2 with self_play=True), build a
    # SelfPlayManager for the requested mode and inject the initial opponent.
    # The greedy loops refresh the opponent at the end of each generation.
    _self_play_manager: Any = None
    if hasattr(env, "set_opponent_policy") and training_params.get("self_play"):
        from framework.self_play import SelfPlayManager

        _sp_mode = str(training_params.get("self_play_mode", "exact"))
        _sp_mutation_scale = float(training_params.get("self_play_mutation_scale", mutation_scale))
        _sp_top_n = int(training_params.get("self_play_top_n", 5))
        _self_play_manager = SelfPlayManager(
            mode=_sp_mode,
            mutation_scale=_sp_mutation_scale,
            top_n=_sp_top_n,
        )
        _initial_opponent = _self_play_manager.build_initial_opponent(best_policy)
        env.set_opponent_policy(_initial_opponent)
        logger.info(
            "Self-play enabled: mode=%r, opponent initialised from current policy weights.",
            _sp_mode,
        )

    # ── common random numbers (issue #583) ────────────────────────────────────
    episode_seed_base = _resolve_episode_seed_base(env, training_params, loop_type, policy_type, game_name)
    confirm_episodes = _resolve_confirm_episodes(training_params, loop_type, policy_type)

    # ── intra-run parallel evaluation (issue #229) ────────────────────────────
    evaluator = _maybe_build_evaluator(
        n_workers=int(training_params.get("n_workers", 1) or 1),
        policy_type=policy_type,
        loop_kind=loop_type,
        policy=best_policy,
        make_env_fn=make_env_fn,
        training_params=training_params,
        in_game_episode_s=in_game_episode_s,
    )

    try:
        if loop_type in ("hill_climbing", "q_learning", "cmaes", "genetic"):
            start_over(best_policy)  # the SB3 and AlphaZero loops call it after their own checks
        if loop_type == "hill_climbing":
            loop: GreedyLoopResult = _greedy_loop(
                env=env,
                policy=best_policy,
                n_sims=n_sims,
                mutation_scale=mutation_scale,
                mutation_share=mutation_share,
                best_reward=best_reward,
                weights_file=weights_file,
                adaptive_mutation=adaptive_mutation,
                patience=patience,
                log_stats_every_n_sims=log_stats_every_n_sims,
                self_play_manager=_self_play_manager,
                budget=budget,
                **kw,
            )
        elif loop_type == "q_learning":
            loop = _greedy_loop_q_learning(
                env=env,
                policy=best_policy,
                n_episodes=n_sims,
                weights_file=weights_file,
                patience=patience,
                log_stats_every_n_sims=log_stats_every_n_sims,
                self_play_manager=_self_play_manager,
                budget=budget,
                **kw,
            )
        elif loop_type == "cmaes":
            loop = _greedy_loop_cmaes(
                env=env,
                policy=best_policy,
                n_generations=n_sims,
                weights_file=weights_file,
                patience=patience,
                evaluator=evaluator,
                log_stats_every_n_sims=log_stats_every_n_sims,
                self_play_manager=_self_play_manager,
                budget=budget,
                episode_seed_base=episode_seed_base,
                confirm_episodes=confirm_episodes,
                **kw,
            )
        elif loop_type == "genetic":
            loop = _greedy_loop_genetic(
                env=env,
                policy=best_policy,  # type: ignore[arg-type]
                n_generations=n_sims,
                weights_file=weights_file,
                patience=patience,
                adaptive_mutation=adaptive_mutation,
                evaluator=evaluator,
                log_stats_every_n_sims=log_stats_every_n_sims,
                self_play_manager=_self_play_manager,
                budget=budget,
                episode_seed_base=episode_seed_base,
                confirm_episodes=confirm_episodes,
                **kw,  # type: ignore[arg-type]
            )
        elif loop_type == "sb3":
            from framework.sb3_support import run_sb3_loop

            loop = run_sb3_loop(
                env=env,
                policy=best_policy,
                n_sims=n_sims,
                weights_file=weights_file,
                training_params=training_params,
                obs_spec=obs_spec,
                patience=patience,
                log_stats_every_n_sims=log_stats_every_n_sims,
                budget=budget,
                before_training=start_over,
                **kw,
            )
        elif loop_type == "alphazero":
            from framework.alphazero import run_alphazero_loop

            loop = run_alphazero_loop(
                before_training=start_over,
                env=env,
                policy=best_policy,
                n_sims=n_sims,
                weights_file=weights_file,
                training_params=training_params,
                patience=patience,
                log_stats_every_n_sims=log_stats_every_n_sims,
                **kw,
            )
        else:
            raise ValueError(f"Unknown LOOP_TYPE on {type(best_policy).__name__}: {loop_type!r}")
    finally:
        if evaluator is not None:
            evaluator.close()

    budget.flush(complete=True if loop.early_stopped else None)

    env.close()
    if live_monitor is not None:
        live_monitor.close()

    logger.info("=== Training complete — best total reward: %+.1f ===", loop.best_reward)

    t_end = datetime.datetime.now()
    fmt = "%Y-%m-%d %H:%M:%S"
    timings = {
        "start": t_start.strftime(fmt),
        "end": t_end.strftime(fmt),
        "total_s": (t_end - t_start).total_seconds(),
        "probe_s": (t_after_probe - t_start).total_seconds() if t_after_probe else None,
        "cold_start_s": ((t_after_cold - t_after_probe).total_seconds() if t_after_cold and t_after_probe else None),
        "greedy_s": (t_end - t_greedy_start).total_seconds(),
    }

    data = ExperimentData(
        experiment_name=experiment_name,
        probe_results=probe_results,
        cold_start_restarts=cold_start_data,
        greedy_sims=loop.greedy_sims,
        probe_floor=probe_best,
        weights_file=weights_file,
        reward_config_file=reward_config_file,
        training_params=training_params or {},
        timings=timings,
        track=track,
        early_stopped=loop.early_stopped,
        early_stop_sim=loop.early_stop_sim,
        code_version=code_version(),
    )

    # A budgeted chunk that ran nothing must not overwrite the previous results.
    if save_results_fn is not None and (loop.greedy_sims or not budget.active):
        experiment_dir = os.path.dirname(weights_file)
        save_results_fn(data, os.path.join(experiment_dir, "results"))

    if budget.active and loop.greedy_sims:
        # This chunk's per-iteration record, archived by scripts/long_run.py.
        save_experiment_data_json(data, os.path.join(os.path.dirname(weights_file), "results"), CHUNK_DATA_NAME)

    return data.slim_for_summary()
