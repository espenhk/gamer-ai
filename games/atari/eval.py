"""Atari evaluation mode — load a saved policy and watch it play.

SB3 models and the champion weights are loaded, played on held-out seeds and
written to a results file by ``framework.evaluate``, as for the other games.
Atari keeps its own entry point for the game window and because it also plays
the champions that evaluator refuses (Q-tables, ``neural_dqn``, ``reinforce``,
``lstm``).
"""

from __future__ import annotations

import dataclasses
import logging
import os

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def eval_atari(experiment_name: str, args) -> dict | None:
    """``main.py --eval --game atari``; returns what it wrote, or ``None`` if interrupted."""
    import games.atari.policies  # noqa: F401 — old class names; registration lives in framework/
    from framework.evaluate import (
        _DETERMINISTIC_CHAMPION_POLICIES,
        check_training_seed,
        evaluate_policy,
        held_out_seeds,
        load_saved_policy,
        write_eval_result,
    )
    from framework.experiment import ExperimentLookupError, find_experiment
    from framework.obs_fingerprint import check_io_encoding, check_obs_fingerprint
    from framework.policies import POLICY_REGISTRY, start_evaluation
    from framework.sb3_policies import _SB3Policy
    from games.atari.actions import io_encoding_for
    from games.atari.adapter import AtariAdapter
    from games.atari.obs_spec import ATARI_OBS_SPEC

    adapter = AtariAdapter()
    try:
        found = find_experiment(adapter, experiment_name, getattr(args, "track", None), must_exist=True)
    except ExperimentLookupError as exc:
        raise SystemExit(f"{exc}\nTrain first with:  python main.py <name> --game atari") from exc
    experiment_dir, track_override = found.path, found.track
    weights_file = os.path.join(experiment_dir, "policy_weights.yaml")

    p = found.params
    if p is None:  # only the master config's own folder can lack the file
        with open(os.path.join(adapter.config_dir, "training_params.yaml")) as f:
            p = yaml.safe_load(f)

    map_name = track_override or p.get("map_name", "Pong-v5")
    num_episodes: int = getattr(args, "num_episodes", None) or 1
    model = getattr(args, "eval_model", None)
    max_episode_time_s: float = float(p.get("in_game_episode_s", 60.0))
    policy_type: str = p.get("policy_type", "genetic")
    policy_params: dict = p.get("policy_params") or {}

    policy_cls = POLICY_REGISTRY.get(policy_type)
    if policy_cls is None:
        raise SystemExit(f"Unknown policy_type {policy_type!r} — was the experiment trained with a valid policy?")

    # An SB3 run that was stopped early has a model zip but no weights file yet.
    sb3 = issubclass(policy_cls, _SB3Policy)
    models = ("final", "best") if sb3 else ("mean",) if policy_type == "cmaes" else ()
    if model is not None and model not in models:
        raise SystemExit(f"--eval-model {model} does not apply to {policy_type!r}.")
    if not sb3 and not os.path.exists(weights_file):
        raise SystemExit(
            f"No champion weights found at: {weights_file}\nThe experiment may not have completed a greedy phase yet."
        )

    spec = adapter.build_game_spec(
        os.path.basename(experiment_dir),
        experiment_dir,
        weights_file,
        os.path.join(experiment_dir, "reward_config.yaml"),
        # The env and action table are the adapter's, as in training, with a game window.
        {**p, "policy_type": policy_type, "in_game_episode_s": max_episode_time_s, "render_mode": "human"},
        track_override,
    )
    try:
        check_training_seed(adapter.name, policy_params)
        seeds = held_out_seeds(num_episodes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    io_encoding = io_encoding_for(policy_type)
    try:
        if sb3 or policy_type in _DETERMINISTIC_CHAMPION_POLICIES:
            policy, loaded = load_saved_policy(spec, policy_type, policy_params, model)
        else:
            if io_encoding is not None:
                check_io_encoding(weights_file, io_encoding)
            check_obs_fingerprint(weights_file, ATARI_OBS_SPEC)
            policy = policy_cls._construct_or_resume(
                obs_spec=ATARI_OBS_SPEC,
                head_names=["action"],
                discrete_actions=spec.discrete_actions,
                weights_file=weights_file,
                policy_params=policy_params,
                re_initialize=False,
            )
            loaded = {"model": "champion", "model_file": weights_file}
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    if policy_type == "reinforce":
        # It samples its actions: seeded, so that a second evaluation repeats the first.
        policy._rng = np.random.default_rng(seeds[0])
    action_note = loaded.get("action_selection") or start_evaluation(policy)
    if action_note:
        loaded["action_selection"] = action_note

    print()
    print("=" * 56)
    print("  Atari Evaluation Mode")
    print("=" * 56)
    print(f"  Game:     {map_name}")
    print(f"  Policy:   {policy_type}")
    print(f"  Weights:  {loaded['model_file']}")
    if action_note:
        print(f"  Actions:  {action_note}")
    print(f"  Episodes: {num_episodes}")
    print("=" * 56)
    print()

    # Built here, so that an interrupt while the game starts is not taken for one during play.
    env = spec.make_env_fn()
    spec = dataclasses.replace(spec, make_env_fn=lambda: env)

    rows: list[dict] = []  # one per requested episode

    def _report(row: dict) -> None:
        rows.append(row)
        print(f"  Episode {len(rows)}/{num_episodes}  score={_score(row):.1f}  steps={row['steps']}")

    settings = {"track": spec.track}
    interrupted = False
    try:
        evaluate_policy(spec, policy, seeds, settings, on_row=_report)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[Eval] Interrupted by user; no results file written.")

    if not rows:
        return None
    _print_summary([_score(r) for r in rows], [r["steps"] for r in rows])
    unseen, steps = getattr(policy, "eval_unseen_counts", (0, 0))
    if steps:
        print(f"  Unseen states: {unseen}/{steps} steps ({unseen / steps:.0%}) were not in the Q-table (action 0).")
    if interrupted:
        return None
    return write_eval_result(adapter, experiment_dir, p, loaded, settings, rows, getattr(args, "eval_output", None))


def _score(row: dict) -> float:
    """The native game score; the shaped reward only if the env reports none."""
    return row.get("native_return", row["reward"])


def _print_summary(scores: list[float], lengths: list[int]) -> None:
    arr = np.array(scores, dtype=float)
    len_arr = np.array(lengths, dtype=float)
    print()
    print("=" * 56)
    print("  Aggregate Results")
    print("=" * 56)
    print(f"  Episodes : {len(scores)}")
    print(f"  Score    : mean={arr.mean():.1f}  σ={arr.std():.1f}  min={arr.min():.1f}  max={arr.max():.1f}")
    print(f"  Steps    : mean={len_arr.mean():.0f}  σ={len_arr.std():.0f}")
    print("=" * 56)
    print()
