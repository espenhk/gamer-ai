"""Held-out evaluation of a saved policy (``main.py <experiment> --eval``).

For games whose env replays an episode from ``reset(seed=...)``
(:data:`SEEDED_EVAL_GAMES`).  The env comes from the game adapter and the
experiment's own config files, exactly as in training; actions are
deterministic and nothing is trained or written back to the experiment except
the results JSON.

Held-out seeds are ``HELD_OUT_SEED_BASE + i``.  Training never draws from them:
it either resets without a seed (OS entropy) or, for SB3 with
``policy_params.seed``, from that seed's stream, and :func:`check_training_seed`
rejects a training seed inside the reserved range.

SC2 and Atari have their own evaluation modes.  Atari's (``games/atari/eval.py``)
opens a game window and also loads the Q-learning, REINFORCE and LSTM champions,
but loads SB3 models, plays held-out seeds and writes its results file with the
functions here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from framework.experiment import ExperimentLookupError, find_experiment
from framework.fsio import atomic_path

logger = logging.getLogger(__name__)

SEEDED_EVAL_GAMES: tuple[str, ...] = ("car_racing", "gym_classic", "gym_mujoco")

#: Games whose ``--eval`` plays the held-out seeds, so training may not use them.
_HELD_OUT_SEED_GAMES: tuple[str, ...] = (*SEEDED_EVAL_GAMES, "atari")

HELD_OUT_SEED_BASE = 1_000_000_000
#: Size of the reserved range, and so the most episodes one evaluation can play.
HELD_OUT_SEED_COUNT = 10_000
DEFAULT_EVAL_EPISODES = 100

#: Numpy policies that act deterministically once loaded from their weights file.
_DETERMINISTIC_CHAMPION_POLICIES = ("hill_climbing", "genetic", "neural_net", "cmaes")


def held_out_seeds(n: int) -> list[int]:
    """The first *n* held-out seeds; a longer evaluation extends a shorter one."""
    if not 1 <= n <= HELD_OUT_SEED_COUNT:
        raise ValueError(f"number of evaluation episodes must be 1..{HELD_OUT_SEED_COUNT}, got {n}")
    return list(range(HELD_OUT_SEED_BASE, HELD_OUT_SEED_BASE + n))


def check_training_seed(game_name: str, policy_params: dict | None) -> None:
    """Raise if a game with held-out evaluation seeds is asked to train on a held-out seed."""
    seed = (policy_params or {}).get("seed")
    if game_name not in _HELD_OUT_SEED_GAMES or seed is None:
        return
    if HELD_OUT_SEED_BASE <= int(seed) < HELD_OUT_SEED_BASE + HELD_OUT_SEED_COUNT:
        raise ValueError(
            f"policy_params.seed={seed} is reserved for held-out evaluation "
            f"({HELD_OUT_SEED_BASE}..{HELD_OUT_SEED_BASE + HELD_OUT_SEED_COUNT - 1}); pick another training seed."
        )


def saved_model_path(weights_file: str, model: str) -> str:
    """The SB3 file of *model*: ``"final"`` (resume checkpoint) or ``"best"``."""
    from framework.sb3_policies import _checkpoint_zip_path, _model_zip_path

    path = (_checkpoint_zip_path if model == "final" else _model_zip_path)(weights_file)
    if not os.path.exists(path):
        other = "best" if model == "final" else "final"
        raise FileNotFoundError(f"No {model} model at {path} (try the {other!r} model).")
    return path


def resolve_model_source(source: str, model: str | None = None) -> tuple[str, str]:
    """``(model_zip, weights_file)`` for an experiment directory or a model zip.

    *model* (``"final"``, the default, or ``"best"``) picks the file inside a
    directory.  *weights_file* locates the experiment's side files (scale record,
    replay buffer).
    """
    if model not in (None, "final", "best"):
        raise ValueError(f"model must be 'final' or 'best', got {model!r}")
    if os.path.isdir(source):
        weights_file = os.path.join(source, "policy_weights.yaml")
        return saved_model_path(weights_file, model or "final"), weights_file
    if not os.path.isfile(source):
        raise FileNotFoundError(f"No experiment directory or model file at {source}")
    if model is not None:
        raise ValueError(f"{source} is a model file; 'final'/'best' only chooses inside an experiment directory.")
    base = os.path.splitext(source)[0]
    for suffix in ("_sb3_checkpoint", "_sb3_model"):
        base = base.removesuffix(suffix)
    return source, base + ".yaml"


def load_saved_policy(game_spec: Any, policy_type: str, policy_params: dict, model: str | None) -> tuple[Any, dict]:
    """Load a trained policy for inference.

    *model* selects the SB3 file: ``"final"`` (default; the resume checkpoint,
    i.e. the state at the last save) or ``"best"`` (saved at the best single
    training episode).  The numpy policies keep their champion; ``cmaes`` also
    has ``"mean"``, the search mean saved after every generation.

    Returns ``(policy, info)`` where *info* says what was loaded.
    """
    from framework.obs_fingerprint import check_io_encoding, check_obs_fingerprint
    from framework.policies import POLICY_REGISTRY, start_evaluation
    from framework.sb3_policies import _checkpoint_zip_path, _model_zip_path, _SB3Policy
    from framework.training import _make_policy, _mean_weights_path

    weights_file = game_spec.weights_file
    cls = POLICY_REGISTRY.get(policy_type)
    if cls is None:
        raise ValueError(f"Unknown policy_type {policy_type!r}")
    io_encoding = getattr(game_spec, "io_encoding", None)

    # An experiment with nothing saved has no record either: say "no model", not "wrong encoding".
    saved = (weights_file, _checkpoint_zip_path(weights_file), _model_zip_path(weights_file))
    if io_encoding is not None and any(os.path.exists(path) for path in saved):
        check_io_encoding(weights_file, io_encoding)

    policy: Any
    if issubclass(cls, _SB3Policy):
        if model == "mean":
            raise ValueError(f"--eval-model mean applies to cmaes, not {policy_type!r}.")
        model = model or "final"
        path = saved_model_path(weights_file, model)
        check_obs_fingerprint(weights_file, game_spec.obs_spec)
        policy = cls(
            obs_spec=game_spec.obs_spec,
            discrete_actions=game_spec.discrete_actions,
            weights_file=weights_file,
            policy_params=policy_params,
        )
        sb3_model = cls._resolve_algo().load(path, device="cpu")
        policy.set_model(sb3_model)
        info = {"model": model, "model_file": path, "num_timesteps": int(sb3_model.num_timesteps)}
        info["action_selection"] = start_evaluation(policy)
        return policy, info

    if policy_type not in _DETERMINISTIC_CHAMPION_POLICIES:
        raise ValueError(
            f"--eval does not support policy_type={policy_type!r}: it supports the SB3 policies and "
            f"{', '.join(_DETERMINISTIC_CHAMPION_POLICIES)}."
        )
    use_mean = model == "mean" and policy_type == "cmaes"
    if model is not None and not use_mean:
        raise ValueError(f"--eval-model {model} does not apply to {policy_type!r}.")
    load_file = _mean_weights_path(weights_file) if use_mean else weights_file
    if not os.path.exists(load_file):
        raise FileNotFoundError(f"No saved weights at {load_file}")
    check_obs_fingerprint(weights_file, game_spec.obs_spec)
    policy = _make_policy(
        policy_type,
        obs_spec=game_spec.obs_spec,
        head_names=game_spec.head_names,
        discrete_actions=game_spec.discrete_actions,
        weights_file=load_file,
        policy_params=policy_params,
        re_initialize=False,
        game_name=game_spec.game_name,
    )
    return policy, {"model": "mean" if use_mean else "champion", "model_file": load_file}


def _run_episode(env: Any, policy: Any, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    policy.on_episode_start(info=info)
    reward_total, native_total, has_native, steps = 0.0, 0.0, False, 0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        reward_total += float(reward)
        if "native_reward" in info:
            has_native = True
            native_total += float(info["native_reward"])
        steps += 1
    row = {"seed": seed, "steps": steps, "reward": reward_total, "termination_reason": info.get("termination_reason")}
    if has_native:
        row["native_return"] = native_total
        row["standard_score"] = native_total
    row.update(info.get("episode_metrics") or {})
    if info.get("finish_time_s") is not None:
        row["lap_time_s"] = float(info["finish_time_s"])
    return row


def summarise(rows: list[dict], solved_score: float | None = None, setting_note: str | None = None) -> dict:
    """Aggregate per-episode *rows*; std is the population standard deviation."""

    def _stats(key: str) -> dict:
        values = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(values.mean()), "std": float(values.std()), "median": float(np.median(values))}

    summary: dict[str, Any] = {"episodes": len(rows), "reward": _stats("reward")}
    if all("standard_score" in r for r in rows):
        summary["standard_score"] = _stats("standard_score")
        summary["native_return"] = _stats("native_return")
        summary["estimated_episodes"] = sum(bool(r.get("standard_score_estimated")) for r in rows)
        if solved_score is not None:
            solved = sum(r["standard_score"] >= solved_score for r in rows)
            summary["solved_score"] = solved_score
            summary["share_at_solved_score"] = solved / len(rows)
    if all("off_track_cutoff" in r for r in rows):
        summary["off_track_cutoffs"] = sum(bool(r["off_track_cutoff"]) for r in rows)
    if setting_note:
        summary["note"] = setting_note
    if all("lap_completed" in r for r in rows):
        summary["lap_completion_rate"] = sum(bool(r["lap_completed"]) for r in rows) / len(rows)
        times = [r["lap_time_s"] for r in rows if "lap_time_s" in r]
        summary["lap_time_s"] = (
            {"mean": float(np.mean(times)), "median": float(np.median(times)), "best": float(min(times))}
            if times
            else None
        )
    return summary


def evaluate_policy(
    game_spec: Any,
    policy: Any,
    seeds: list[int],
    settings: dict | None = None,
    on_row: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Play one episode per seed in a fresh env from *game_spec*.

    *settings*, if given, gets the env's step cap: ``max_episode_steps``, what the
    experiment's length keys resolve to.  *on_row* is called with each episode's row
    as it finishes.
    """
    env = game_spec.make_env_fn()
    try:
        if settings is not None and hasattr(env, "max_episode_steps"):
            settings["max_episode_steps"] = env.max_episode_steps
        # A game's own early episode cut-offs are off, so scores are exact.
        if hasattr(env, "play_out_episodes"):
            env.play_out_episodes()
        if policy.LOOP_TYPE == "sb3":
            from framework.sb3_support import wrap_env_for_sb3

            env = wrap_env_for_sb3(env, policy, game_spec.obs_spec)
        rows = []
        for i, seed in enumerate(seeds):
            rows.append(_run_episode(env, policy, seed))
            if on_row is not None:
                on_row(rows[-1])
            logger.info(
                "[eval] %d/%d seed=%d  %s",
                i + 1,
                len(seeds),
                seed,
                "  ".join(
                    f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items() if k != "seed"
                ),
            )
        return rows
    finally:
        env.close()


def write_eval_result(
    adapter: Any,
    experiment_dir: str,
    params: dict,
    loaded: dict,
    settings: dict,
    rows: list[dict],
    output: str | None = None,
) -> dict:
    """Write the ``--eval`` results JSON that ``framework.compare_eval`` reads; return it.

    *output* defaults to ``<experiment_dir>/results/eval_<model>.json``.
    """
    from framework.version import code_version

    result = {
        "game": adapter.name,
        "experiment_dir": experiment_dir,
        "policy_type": params.get("policy_type", "hill_climbing"),
        **loaded,
        "code_version": code_version(),
        "settings": settings,
        "first_seed": rows[0]["seed"],
        "summary": summarise(
            rows,
            getattr(adapter, "eval_solved_score", None),
            getattr(adapter, "eval_setting_note", lambda _: None)(params),
        ),
        "episodes": rows,
    }
    output = output or os.path.join(experiment_dir, "results", f"eval_{loaded['model']}.json")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with atomic_path(output) as tmp, open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    print(f"Wrote {output}")
    return result


def eval_saved_policy(adapter: Any, args: Any) -> dict:
    """``main.py --eval`` for :data:`SEEDED_EVAL_GAMES`; returns what it wrote."""
    from framework.obs_fingerprint import obs_spec_as_trained

    try:
        found = find_experiment(adapter, args.experiment, args.track, must_exist=True)
    except ExperimentLookupError as exc:
        raise SystemExit(str(exc)) from exc
    experiment_dir = found.path
    p = found.params
    if p is None:
        raise SystemExit(f"No experiment at {experiment_dir} (pass an experiment name or its directory).")
    name = os.path.basename(experiment_dir)
    game_spec = adapter.build_game_spec(
        name,
        experiment_dir,
        os.path.join(experiment_dir, "policy_weights.yaml"),
        os.path.join(experiment_dir, "reward_config.yaml"),
        p,
        found.track,
    )
    policy_type = p.get("policy_type", "hill_climbing")
    policy_params = p.get("policy_params") or {}
    try:
        check_training_seed(adapter.name, policy_params)
        seeds = held_out_seeds(args.num_episodes or DEFAULT_EVAL_EPISODES)
        former = getattr(game_spec, "former_obs_scales", None)
        spec = obs_spec_as_trained(game_spec.weights_file, game_spec.obs_spec, former)
        if spec is not game_spec.obs_spec:
            env_factory_for = getattr(game_spec, "env_factory_for", None)
            if env_factory_for is not None and spec.behaviours != game_spec.obs_spec.behaviours:
                game_spec = dataclasses.replace(game_spec, make_env_fn=env_factory_for(spec))
            game_spec = dataclasses.replace(game_spec, obs_spec=spec)
        policy, loaded = load_saved_policy(game_spec, policy_type, policy_params, args.eval_model)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    # What framework.compare_eval checks before pairing two files.
    settings = {"track": game_spec.track}
    rows = evaluate_policy(game_spec, policy, seeds, settings)
    return write_eval_result(adapter, experiment_dir, p, loaded, settings, rows, args.eval_output)
