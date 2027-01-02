"""Human-vs-AI interactive play mode for StarCraft 2.

Usage::

    python main.py <experiment_name> --game sc2 --play

Loads the champion policy from a completed experiment directory and
launches a two-player PySC2 session where a human controls one side via
the standard SC2 UI (keyboard + mouse) while the trained AI policy drives
the opponent side via PySC2.

No weight updates occur — this is pure inference for evaluation or fun.

At game end an episode summary is printed: score, game loop, and
win/loss/draw outcome.
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import TYPE_CHECKING

import yaml

from framework.obs_fingerprint import check_obs_fingerprint, recorded_behaviours
from framework.policies import start_evaluation
from games.sc2.client import SC2Client
from games.sc2.own_units import sees_hidden_own

if TYPE_CHECKING:
    import argparse


logger = logging.getLogger(__name__)

_HEAD_NAMES = ["fn_idx", "x", "y", "queue"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def play_sc2(experiment_name: str, args: argparse.Namespace) -> None:
    """Load champion weights and run a human-vs-AI interactive session.

    Parameters
    ----------
    experiment_name :
        Name of a previously trained experiment (must have ``policy_weights.yaml``).
    args :
        Parsed ``argparse.Namespace`` from ``main.py``.  Inspected for
        ``--track`` (map override) and ``--log-level``.
    """
    from framework.experiment import ExperimentLookupError, find_experiment
    from games.sc2.adapter import SC2Adapter  # lazy — avoids pulling pysc2 at import time

    adapter = SC2Adapter()
    try:
        found = find_experiment(adapter, experiment_name, getattr(args, "track", None), must_exist=True)
    except ExperimentLookupError as exc:
        raise SystemExit(f"{exc}\nTrain the agent first:  python main.py {experiment_name} --game sc2") from exc
    experiment_dir, track_override = found.path, found.track
    weights_file = os.path.join(experiment_dir, "policy_weights.yaml")

    p = found.params
    if p is None:  # only the master config's own folder can lack the file
        with open(os.path.join(adapter.config_dir, "training_params.yaml")) as f:
            p = yaml.safe_load(f)

    map_name = track_override or p.get("map_name", "MoveToBeacon")
    step_mul = p.get("step_mul", 1)
    screen_size = p.get("screen_size", 64)
    minimap_size = p.get("minimap_size", 64)
    agent_race = p.get("agent_race", "random")

    obs_spec_preset = p.get("obs_spec_preset")
    if p.get("enable_belief", False):
        # SC2Client yields no belief features: they are added by SC2Env.
        raise SystemExit("--play cannot play a champion trained with enable_belief: true. Use --eval.")
    policy = _load_champion_policy(weights_file, map_name, p)
    action_note = start_evaluation(policy)

    print()
    print("=" * 52)
    print("  SC2 Human-vs-AI Play Mode")
    print("=" * 52)
    print(f"  Map:    {map_name}")
    print(f"  Policy: {weights_file}")
    if action_note:
        print(f"  Actions: {action_note}")
    print("  You (Human) vs the trained AI agent")
    print("  Close the SC2 window or press Ctrl-C to quit")
    print("=" * 52)
    print()

    client = SC2Client(
        map_name=map_name,
        step_mul=step_mul,
        screen_size=screen_size,
        minimap_size=minimap_size,
        agent_race=agent_race,
        obs_spec_preset=obs_spec_preset,
        spread_line_params=p.get("spread_line_params"),
        play_mode=True,
        own_units_on_top=champion_own_units_on_top(weights_file),
    )

    try:
        _run_episode(client, policy)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Play loop
# ---------------------------------------------------------------------------


def _run_episode(client: SC2Client, policy) -> None:
    """Step through one episode and print the summary on termination."""
    obs, info = client.reset()

    if hasattr(policy, "on_episode_start"):
        policy.on_episode_start(info=info)

    step_count = 0

    try:
        while True:
            prev_obs = obs
            action = policy(obs)
            obs, reward, done, info = client.step(action)
            step_count += 1
            # What is available changes during a game: refresh the action mask.
            if getattr(policy, "uses_slot_actions", False) is True:
                policy.on_episode_start(info=info)
            elif hasattr(policy, "update"):
                # As in --eval.  The champion does not learn.
                policy.update(prev_obs, action, reward, obs, done, info=info)

            if done:
                break
    except KeyboardInterrupt:
        print("\n[Play] Interrupted by user.")

    if hasattr(policy, "on_episode_end"):
        policy.on_episode_end()

    _print_summary(info, step_count)


# ---------------------------------------------------------------------------
# Policy loading
# ---------------------------------------------------------------------------


def champion_own_units_on_top(record_file: str) -> bool:
    """Whether the champion recorded beside *record_file* was trained seeing hidden own units."""
    from games.sc2.obs_spec import SC2_OBS_SPEC

    return sees_hidden_own(recorded_behaviours(record_file, SC2_OBS_SPEC))


def _load_champion_policy(
    weights_file: str,
    map_name: str,
    training_params: dict,
    record_file: str | None = None,
):
    """Return the champion policy loaded from *weights_file*.

    The one loader of ``--eval``, ``--play`` and the benchmark.

    *training_params* is the experiment's ``training_params.yaml``.  It supplies
    what the policy was built with in training and the weights file does not
    hold (``agent_race``, ``obs_spec_preset``, ``enable_belief`` and keys of
    ``policy_params``); a value the file does record wins.  ``initial_fn_bias``
    only shapes the start of a run and is not applied.

    *record_file* names the weights file whose observation-scale record applies,
    if not *weights_file* itself (the search mean shares the champion's).

    Detection order:

    1. Explicit ``policy_type`` key in the YAML file — dispatches to the
       matching policy class.
    2. No ``policy_type`` key — structural detection:

       * ``fn_idx_0_weights`` present → multi-head format →
         :class:`~games.sc2.sc2_policies.SC2MultiHeadLinearPolicy`
         (SC2GeneticPolicy / SC2CMAESPolicy champion files)
       * otherwise → per-head format →
         :class:`~games.sc2.policies.SC2LinearPolicy`
         (legacy CMA-ES champion files)
    """
    if not os.path.exists(weights_file):
        if os.path.exists(os.path.splitext(weights_file)[0] + ".npz"):
            raise SystemExit(
                f"{os.path.dirname(weights_file)} holds only an .npz champion (sc2_cnn). "
                "--play, --eval and the benchmark cannot load it."
            )
        raise SystemExit(
            f"No champion weights found at: {weights_file}\nTrain the agent first to generate champion weights."
        )

    from games.sc2.obs_spec import get_spec

    obs_spec = get_spec(map_name, preset=training_params.get("obs_spec_preset"))

    if training_params.get("enable_belief", False):
        from pathlib import Path

        from games.sc2.belief_schema import extend_obs_spec, load_belief_config

        _cfg_path = Path(__file__).parent / "config" / "belief_config.yaml"
        belief_cfg = load_belief_config(_cfg_path)
        obs_spec = extend_obs_spec(obs_spec, belief_cfg)

    # The observation the champion was trained with.
    obs_spec = recorded_behaviours(record_file or weights_file, obs_spec)
    check_obs_fingerprint(record_file or weights_file, obs_spec)

    with open(weights_file) as f:
        cfg = yaml.safe_load(f) or {}

    race = training_params.get("agent_race", "random")
    pp = training_params.get("policy_params") or {}

    def _multi_head():
        from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

        # As in training, a subset that differs from the file's raises (unset
        # means all functions).  Only with no config at all does the file decide.
        fn_ids = pp.get("fn_subset") if training_params else cfg.get("fn_subset")
        return SC2MultiHeadLinearPolicy.load(weights_file, obs_spec, race=race, fn_ids=fn_ids)

    def _lstm():
        from games.sc2.sc2_policies import SC2LSTMPolicy

        saved = {"reset_on_episode": pp.get("reset_on_episode", True), **cfg}
        return SC2LSTMPolicy.from_cfg(saved, obs_spec, race=race)

    policy_type = cfg.get("policy_type")
    logger.info("[Play] Loading champion policy (type=%s) from %s", policy_type, weights_file)

    if "per_unit_orders" in cfg:
        from games.sc2.per_unit import SC2PerUnitPolicy

        return SC2PerUnitPolicy.load(weights_file, obs_spec)

    if policy_type in ("sc2_genetic", "sc2_cmaes"):
        return _multi_head()

    if policy_type == "sc2_neural_net":
        from games.sc2.sc2_policies import SC2NeuralNetPolicy

        return SC2NeuralNetPolicy.from_cfg({"race": race, **cfg}, obs_spec)

    if policy_type == "sc2_reinforce":
        saved = {"race": race, **{k: pp[k] for k in ("spatial_std", "gae_lambda") if k in pp}, **cfg}
        return _load_reinforce(saved, obs_spec)

    if policy_type == "sc2_lstm":
        return _lstm()

    if policy_type == "sc2_neural_dqn":
        return _load_neural_dqn({"race": race, **cfg}, obs_spec)

    if policy_type in ("epsilon_greedy", "ucb_q"):
        return _load_q_table(policy_type, {**pp, **cfg}, obs_spec, weights_file)

    if policy_type == "sc2_cnn":
        # SC2CNNEvolutionPolicy saves its champion as a .npz file (not YAML).
        # The companion .npz path is weights_file with .yaml → .npz.
        npz_path = weights_file.replace(".yaml", ".npz")
        if not os.path.exists(npz_path):
            raise SystemExit(
                f"sc2_cnn champion not found at: {npz_path}\nTrain the agent first to generate champion weights."
            )
        import numpy as _np

        from games.sc2.cnn_policy import SC2CNNEvolutionPolicy

        with _np.load(npz_path) as _data:
            n_channels = int(_data["n_channels"])
        policy = SC2CNNEvolutionPolicy(n_channels=n_channels, obs_spec=obs_spec, race=race)
        policy.load_champion(npz_path)
        return policy

    if policy_type == "neural_dqn":
        warnings.warn(
            "Bare-name policy_type 'neural_dqn' is deprecated for SC2. "
            "Use 'sc2_neural_dqn' in training configs. Loading legacy champion for play only.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _load_neural_dqn(cfg, obs_spec)

    if policy_type == "reinforce":
        warnings.warn(
            "Bare-name policy_type 'reinforce' is deprecated for SC2. "
            "Use 'sc2_reinforce' in training configs. Loading legacy champion for play only.",
            DeprecationWarning,
            stacklevel=2,
        )
        if any(k in cfg for k in ("weights", "biases", "baseline_value")) and "trunk_weights" not in cfg:
            raise SystemExit(
                "Unsupported legacy SC2 bare-name 'reinforce' weights format detected. "
                "This format was removed; retrain/save with policy_type 'sc2_reinforce'."
            )
        return _load_reinforce(cfg, obs_spec)

    if policy_type == "lstm":
        warnings.warn(
            "Bare-name policy_type 'lstm' is deprecated for SC2. "
            "Use 'sc2_lstm' in training configs. Loading legacy champion for play only.",
            DeprecationWarning,
            stacklevel=2,
        )
        if any(k in cfg for k in ("W_fn", "W_x", "W_y", "W_queue")):
            raise SystemExit(
                "Unsupported legacy SC2 bare-name 'lstm' weights format detected. "
                "This format was removed; retrain/save with policy_type 'sc2_lstm'."
            )
        from games.sc2.sc2_policies import SC2LSTMPolicy

        if "W_out" in cfg:
            return SC2LSTMPolicy.from_cfg(cfg, obs_spec)
        raise SystemExit(
            "Unsupported SC2 bare-name 'lstm' weights format. Use a champion saved with policy_type 'sc2_lstm'."
        )

    # No explicit policy_type — detect format by key structure.
    # The evolutionary champions carry no policy_type tag.  SC2HierarchicalLinearPolicy
    # is checked first: it also has fn_idx_0_weights keys.
    # Legacy CMA-ES saves via SC2LinearPolicy.save() → fn_idx_weights / x_weights.
    if policy_type in (None, "sc2_hierarchical") and "meta_0_weights" in cfg:
        from games.sc2.sc2_policies import SC2HierarchicalLinearPolicy

        return SC2HierarchicalLinearPolicy.from_cfg(cfg, obs_spec, race=race)

    if policy_type is None and ("fn_idx_0_weights" in cfg or "fn_subset" in cfg):
        return _multi_head()

    if policy_type in (None, "cmaes", "genetic") and "fn_idx_weights" in cfg:
        from games.sc2.policies import SC2LinearPolicy

        return SC2LinearPolicy(obs_spec, _HEAD_NAMES, weights_file)

    # Never fall back to a policy that finds none of its keys: it would play all-zero weights.
    raise SystemExit(
        f"Cannot load the SC2 champion at {weights_file}: policy_type={policy_type!r} with no weights this loader reads."
    )


def _load_q_table(policy_type: str, cfg: dict, obs_spec, weights_file: str):
    """Q-table champion for play/eval: greedy, does not learn."""
    from framework.policies import EpsilonGreedyPolicy, UCBQPolicy
    from games.sc2.actions import DISCRETE_ACTIONS

    table_file = os.path.splitext(weights_file)[0] + "_qtable.npz"
    if not os.path.exists(table_file):
        raise SystemExit(f"No Q-table at {table_file} for the {policy_type} champion.")
    cls = EpsilonGreedyPolicy if policy_type == "epsilon_greedy" else UCBQPolicy
    policy = cls._construct_or_resume(
        obs_spec=obs_spec,
        head_names=_HEAD_NAMES,
        discrete_actions=DISCRETE_ACTIONS,
        weights_file=weights_file,
        policy_params={k: v for k, v in cfg.items() if k in cls.VALID_POLICY_PARAMS},
        re_initialize=False,
    )
    policy.set_evaluation()
    return policy


def _load_reinforce(cfg: dict, obs_spec):
    """REINFORCE champion for play/eval: clicks at the mean and does not learn."""
    from games.sc2.sc2_policies import SC2REINFORCEPolicy

    policy = SC2REINFORCEPolicy.from_cfg(cfg, obs_spec)
    policy.set_evaluation()
    return policy


def _load_neural_dqn(cfg: dict, obs_spec):
    """DQN champion for play/eval: greedy, does not learn."""
    from games.sc2.sc2_policies import SC2NeuralDQNPolicy

    policy = SC2NeuralDQNPolicy.from_cfg(cfg, obs_spec)
    policy.set_evaluation()
    return policy


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def _print_summary(info: dict, step_count: int) -> None:
    outcome = info.get("player_outcome")
    if outcome is not None and outcome > 0:
        result = "WIN  (AI)"
    elif outcome is not None and outcome < 0:
        result = "LOSS (AI)"
    else:
        result = "DRAW / INCONCLUSIVE"

    score = info.get("score", 0.0)
    game_loop = info.get("game_loop", 0.0)

    print()
    print("=" * 52)
    print("  Episode Summary")
    print("=" * 52)
    print(f"  AI outcome:  {result}")
    print(f"  Score:       {score:.1f}")
    print(f"  Game loop:   {int(game_loop)}")
    print(f"  Steps:       {step_count}")
    print("=" * 52)
    print()
