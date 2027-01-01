"""Record laps with a saved model: ``main.py <experiment> --game tmnf --eval`` (issue #723).

The experiment's saved policy drives ``--num-episodes`` episodes with
deterministic actions and its own settings, with every episode recorded.
Nothing is trained, and the only things written are a new
``<experiment>/eval_laps/<UTC stamp>/`` folder (``recordings/``, the results
JSON and the race trace figure), or the JSON at ``--eval-output``.

Lap times are the game's finish times (see ``RLClient``, "Finish handling").
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import numpy as np

from framework.evaluate import load_saved_policy
from framework.experiment import ExperimentLookupError, find_experiment
from framework.fsio import atomic_path
from framework.version import code_version
from games.tmnf.recording import RecordingConfig, iter_episodes

logger = logging.getLogger(__name__)

DEFAULT_EPISODES = 3
EVAL_DIRNAME = "eval_laps"


def _new_run_dir(experiment_dir: str) -> str:
    """A folder no earlier evaluation wrote to (not created here)."""
    base = os.path.join(experiment_dir, EVAL_DIRNAME, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f"{base}_{n}"
    return path


def _play(env: Any, policy: Any, warmup: Any) -> dict:
    """One episode, with the warm-up the training loop of *policy* applies."""
    obs, info = env.reset()
    warmup_steps = warmup.steps if warmup is not None else 0
    if not warmup_steps:
        policy.on_episode_start(info=info)
    reward_total, steps, done = 0.0, 0, False
    while not done:
        in_warmup = steps < warmup_steps
        obs, reward, terminated, truncated, info = env.step(warmup.action.copy() if in_warmup else policy(obs))
        reward_total += float(reward)
        steps += 1
        done = terminated or truncated
        if in_warmup and (steps == warmup_steps or done):
            policy.on_episode_start(info=info)
    return {"steps": steps, "reward": reward_total, "termination_reason": info.get("termination_reason")}


def eval_tmnf(adapter: Any, args: Any) -> dict:
    """``main.py --eval --game tmnf``; returns what it wrote to the results JSON."""
    try:
        found = find_experiment(adapter, args.experiment, args.track, must_exist=True)
    except ExperimentLookupError as exc:
        raise SystemExit(str(exc)) from exc
    experiment_dir, p = found.path, found.params
    reward_cfg_file = os.path.join(experiment_dir, "reward_config.yaml")
    if p is None or not os.path.isfile(reward_cfg_file):
        raise SystemExit(f"{experiment_dir} needs its training_params.yaml and reward_config.yaml.")

    # The experiment's settings, with every episode recorded into a folder of its own.
    params = {**p, "record_episodes": True, "record_every_n_episodes": 1, "track_best_lap": True}
    params["record_trace_every_ticks"] = p.get("record_trace_every_ticks") or RecordingConfig.trace_every_ticks
    run_dir = _new_run_dir(experiment_dir)
    game_spec = adapter.build_game_spec(
        os.path.basename(experiment_dir),
        experiment_dir,
        os.path.join(experiment_dir, "policy_weights.yaml"),
        reward_cfg_file,
        params,
        found.track,
        recording_root=run_dir,
    )
    policy_type = p.get("policy_type", "hill_climbing")
    try:
        policy, loaded = load_saved_policy(game_spec, policy_type, p.get("policy_params") or {}, args.eval_model)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    episodes = args.num_episodes or DEFAULT_EPISODES
    sb3 = policy.LOOP_TYPE == "sb3"
    # The SB3 loop trains without a warm-up; the framework loops force one.
    warmup = None if sb3 else adapter.build_warmup(p)
    env = game_spec.make_env_fn()
    rows = []
    try:
        if sb3:
            from framework.sb3_support import wrap_env_for_sb3

            env = wrap_env_for_sb3(env, policy, game_spec.obs_spec)
        for i in range(episodes):
            rows.append(_play(env, policy, warmup))
            logger.info("[eval] episode %d/%d: %s", i + 1, episodes, rows[-1])
    finally:
        env.close()

    recorded = list(iter_episodes(run_dir))
    if len(recorded) != len(rows):
        raise SystemExit(f"{len(rows)} episodes were driven but {len(recorded)} recorded; see the log ({run_dir}).")
    for row, episode in zip(rows, recorded):
        row["progress"] = episode.progress
        row["lap_times_s"] = [r.finish_time_ms / 1000.0 for r in episode.races if r.finish_time_ms is not None]
    laps = [t for row in rows for t in row["lap_times_s"]]
    result = {
        "game": adapter.name,
        "experiment_dir": experiment_dir,
        "policy_type": policy_type,
        **loaded,
        "code_version": code_version(),
        "recordings_dir": os.path.join(run_dir, "recordings"),
        "summary": {
            "episodes": len(rows),
            "laps_finished": len(laps),
            "best_lap_s": min(laps) if laps else None,
            "median_lap_s": float(np.median(laps)) if laps else None,
            "note": "Lap times are the game's finish times; a finish the game did not report is timed "
            "where the car passed the end of the centre line.",
        },
        "episodes": rows,
    }
    output = args.eval_output or os.path.join(run_dir, f"eval_{loaded['model']}.json")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with atomic_path(output) as tmp, open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    print(f"Wrote {output}")

    try:
        from games.tmnf.lap_trace import plot_recording

        figure = plot_recording(run_dir)
        if figure:
            print(f"Wrote {figure}")
    except Exception:  # the recordings and results are already on disk
        logger.warning("Could not draw the race trace of %s", run_dir, exc_info=True)
    return result
