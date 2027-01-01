"""Atari evaluation mode — load a champion policy and watch it play."""

from __future__ import annotations

import logging
import os

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def eval_atari(experiment_name: str, args) -> None:
    import games.atari.policies  # noqa: F401 — old class names; registration lives in framework/
    from framework.experiment import ExperimentLookupError, find_experiment
    from framework.obs_fingerprint import check_io_encoding, check_obs_fingerprint
    from framework.policies import POLICY_REGISTRY, start_evaluation
    from games.atari.actions import DISCRETE_ACTIONS, SCORE_HEAD_POLICY_TYPES, io_encoding_for, score_head_actions
    from games.atari.adapter import AtariAdapter
    from games.atari.env import legal_action_count, make_env
    from games.atari.obs_spec import ATARI_OBS_SPEC

    adapter = AtariAdapter()
    try:
        found = find_experiment(adapter, experiment_name, getattr(args, "track", None), must_exist=True)
    except ExperimentLookupError as exc:
        raise SystemExit(f"{exc}\nTrain first with:  python main.py <name> --game atari") from exc
    experiment_dir, track_override = found.path, found.track
    weights_file = os.path.join(experiment_dir, "policy_weights.yaml")

    if not os.path.exists(weights_file):
        raise SystemExit(
            f"No champion weights found at: {weights_file}\nThe experiment may not have completed a greedy phase yet."
        )

    p = found.params
    if p is None:  # only the master config's own folder can lack the file
        with open(os.path.join(adapter.config_dir, "training_params.yaml")) as f:
            p = yaml.safe_load(f)

    map_name = track_override or p.get("map_name", "Pong-v5")
    num_episodes: int = getattr(args, "num_episodes", 1)
    max_episode_time_s: float = float(p.get("in_game_episode_s", 60.0))
    policy_type: str = p.get("policy_type", "genetic")
    policy_params: dict = p.get("policy_params") or {}

    policy_cls = POLICY_REGISTRY.get(policy_type)
    if policy_cls is None:
        raise SystemExit(f"Unknown policy_type {policy_type!r} — was the experiment trained with a valid policy?")

    io_encoding = io_encoding_for(policy_type)
    if io_encoding is not None:
        check_io_encoding(weights_file, io_encoding)
    check_obs_fingerprint(weights_file, ATARI_OBS_SPEC)
    score_head = policy_type in SCORE_HEAD_POLICY_TYPES
    policy = policy_cls._construct_or_resume(
        obs_spec=ATARI_OBS_SPEC,
        head_names=["action"],
        discrete_actions=score_head_actions(legal_action_count(map_name)) if score_head else DISCRETE_ACTIONS,
        weights_file=weights_file,
        policy_params=policy_params,
        re_initialize=False,
    )
    action_note = start_evaluation(policy)

    print()
    print("=" * 56)
    print("  Atari Evaluation Mode")
    print("=" * 56)
    print(f"  Game:     {map_name}")
    print(f"  Policy:   {policy_type}")
    print(f"  Weights:  {weights_file}")
    if action_note:
        print(f"  Actions:  {action_note}")
    print(f"  Episodes: {num_episodes}")
    print("=" * 56)
    print()

    env = make_env(
        experiment_dir=experiment_dir,
        map_name=map_name,
        max_episode_time_s=max_episode_time_s,
        render_mode="human",
        row_actions=io_encoding is None,
        centre_obs=score_head,
    )

    scores: list[float] = []
    lengths: list[int] = []

    try:
        for ep in range(num_episodes):
            score, steps = _run_episode(env, policy, ep + 1, num_episodes)
            scores.append(score)
            lengths.append(steps)
    except KeyboardInterrupt:
        print("\n[Eval] Interrupted by user.")
    finally:
        env.close()

    if scores:
        _print_summary(scores, lengths)
        unseen, steps = getattr(policy, "eval_unseen_counts", (0, 0))
        if steps:
            print(f"  Unseen states: {unseen}/{steps} steps ({unseen / steps:.0%}) were not in the Q-table (action 0).")


def _run_episode(env, policy, ep_idx: int, total: int) -> tuple[float, int]:
    obs, info = env.reset()

    if hasattr(policy, "on_episode_start"):
        policy.on_episode_start(info=info)

    cumulative_reward = 0.0
    steps = 0
    done = False

    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        cumulative_reward += reward
        steps += 1

    if hasattr(policy, "on_episode_end"):
        policy.on_episode_end()

    print(f"  Episode {ep_idx}/{total}  score={cumulative_reward:.1f}  steps={steps}")
    return cumulative_reward, steps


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
