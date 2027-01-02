"""
grid_search.py — Run a Cartesian-product sweep over training and reward params.

Usage (from tmnf/):
    python grid_search.py config/my_grid.yaml [--no-interrupt]

Config format (YAML):
    base_name: "gs_v1"
    track: a03_centerline       # stem of tracks/<track>.npy (default: a03_centerline)
    training_params:
        speed: 10.0
        n_sims: 50
        mutation_scale: [0.05, 0.1, 0.2]   # list = search axis
        ...
    reward_params:
        centerline_weight: [-0.1, -0.5]     # list = search axis
        accel_bonus: 1.0
        ...

Any param set to a list becomes a search axis; all others are fixed.
One experiment is run per unique combination. Names encode only the varied params.
Results are written to experiments/<game>/<policy>/<map>/<base_name>/<params>/.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import filecmp
import hashlib
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid as _uuid
from collections import deque
from collections.abc import Iterator
from functools import partial
from time import sleep
from typing import Any

import numpy as np
import yaml

from framework.discard import saved_policy_paths
from framework.env_loader import load_dotenv
from framework.experiment import POLICY_PARAM_MAP as _POLICY_PARAM_MAP  # noqa: F401 (re-export)
from framework.experiment import build_policy_params as _build_policy_params
from framework.experiment import saved_training_params
from framework.obs_fingerprint import (
    check_io_encoding,
    fingerprint_path,
    has_saved_model,
    obs_spec_as_trained,
    read_record_scales,
    starts_over,
)
from framework.policies import (
    DEFAULT_N_BINS,
    LINEAR_OUTPUT_KEYS,
    POLICY_REGISTRY,
    QTableRefused,
    check_linear_output,
    check_saved_qtable,
    mark_clone_trainer_state,
)

load_dotenv()

from distributed.coordinator import Coordinator, NoWorkersError
from distributed.protocol import ComboSpec
from framework.game_adapter import GAME_ADAPTERS
from framework.run_budget import RunBudget
from framework.run_config import RunConfig, WarmStart
from framework.training import train_rl
from framework.version import code_version

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Param name → short abbreviation for experiment directory names
# ---------------------------------------------------------------------------

_ABBREV = {
    # training params
    "track": "trk",
    "track_name": "tn",
    "speed": "speed",
    "game": "gm",
    "n_sims": "nsims",
    "in_game_episode_s": "ep",
    "mutation_scale": "ms",
    "mutation_share": "mshare",
    "adaptive_mutation": "am",
    "probe_s": "probe",
    "cold_restarts": "cr",
    "cold_sims": "cs",
    "n_lidar_rays": "nlr",
    "n_vision": "nv",
    "policy_type": "pt",
    "policy_params": "pp",
    "patience": "pat",
    "decision_offset_pct": "dec",
    "action_window_ticks": "awt",
    "map_name": "map",
    "agent_race": "ar",
    "bot_difficulty": "bd",
    "step_mul": "stm",
    "screen_size": "ss",
    "screen_layers": "scl",
    "minimap_size": "mms",
    "minimap_layers": "mml",
    "obs_spec_preset": "osp",
    "spread_line_params": "spl",
    "enable_belief": "eb",
    "self_play": "slp",
    "max_apm": "apm",
    "apm_burst_s": "apmb",
    "log_stats_every_n_sims": "lsens",
    "record_episodes": "rec",
    "record_every_n_episodes": "recn",
    "record_trace_every_ticks": "rect",
    "record_chunk_episodes": "recc",
    "record_max_mb": "recmb",
    "track_best_lap": "tbl",
    "bc_max_demo_steps": "bcmds",
    "bc_max_demo_time_s": "bcmdt",
    "initial_extreme_random_fraction": "ierf",
    "initial_extreme_random_runs": "ierr",
    # gym_classic training params
    "use_env_episode_length": "ueel",
    "max_episode_steps": "mes",
    "discrete_levels": "dlv",
    "render_mode": "rmode",
    # car_racing training params
    "skip_state_render": "ssr",
    # neural_net policy params
    "hidden_sizes": "hs",
    "hidden_size": "hsize",
    "learning_rate": "lr",
    "entropy_coeff": "ec",
    "baseline": "base",
    # neural_dqn params
    "batch_size": "bs",
    "target_update_freq": "tuf",
    "epsilon_decay_steps": "eds",
    # neural_dqn upgrade params (v0.3.1)
    "double_dqn": "ddqn",
    "dueling": "duel",
    "huber_loss": "hub",
    "huber_kappa": "hkap",
    "max_grad_norm": "mgn",
    # genetic policy params
    "population_size": "pop",
    "elite_k": "ek",
    # cmaes policy params
    "initial_sigma": "sigma",
    "covariance": "cov",
    # shared genetic/cmaes policy params
    "eval_episodes": "evep",
    "common_episode_seeds": "ces",
    "champion_confirm_episodes": "cce",
    "episode_seed_base": "esb",
    # epsilon-greedy params
    "epsilon": "eps",
    "epsilon_decay": "ed",
    "epsilon_min": "emin",
    "alpha": "alpha",
    "gamma": "gamma",
    "n_bins": "bins",
    # mcts params
    "mcts_c": "mc",
    # reward params
    "progress_weight": "pw",
    "native_reward_scale": "nrs",
    "centerline_weight": "cw",
    "centerline_exp": "ce",
    "centerline_path": "cpath",
    "score_weight": "scw",
    "beacon_distance_weight": "bdw",
    "speed_weight": "sw",
    "step_penalty": "sp",
    "finish_bonus": "fb",
    "crash_penalty": "cpen",
    "finish_time_weight": "ftw",
    "par_time_s": "par",
    "accel_bonus": "ab",
    "idle_penalty": "ip",
    "idle_worker_penalty": "iwp",
    "idle_bonus": "ib",
    "move_exploration_bonus": "meb",
    "move_exploration_grid_size": "megs",
    "move_exploration_decay_steps": "meds",
    "move_repeat_penalty": "mrp",
    "move_self_penalty": "msp",
    "attack_move_bonus": "amb",
    "click_attack_bonus": "cab",
    "click_attack_cooldown_steps": "cacs",
    "attack_friendly_penalty": "afp",
    "win_bonus": "wb",
    "loss_penalty": "lp",
    "economy_weight": "ew",
    "unit_loss_penalty": "ulp",
    "damage_taken_penalty": "dtp",
    "passive_under_fire_penalty": "pufp",
    "small_selection_bonus": "ssb",
    "attack_bonus": "atb",
    "early_random_action_bonus": "erab",
    "new_action_unlock_bonus": "naub",
    "new_action_usage_bonus": "nausb",
    "resource_banking_penalty": "rbp",
    "mineral_banking_threshold": "mbt",
    "gas_banking_threshold": "gbt",
    "supply_block_penalty": "sbp",
    "supply_growth_bonus": "sgb",
    "worker_growth_bonus": "wgb",
    "army_growth_bonus": "agb",
    "tech_building_bonus": "tbb",
    "expansion_bonus": "exb",
    "scout_bonus": "scb",
    "build_bonus": "bb",
    "build_repeat_penalty": "brp",
    "train_bonus": "trb",
    "train_repeat_penalty": "trp",
    "airborne_penalty": "ap",
    "crash_threshold_m": "ct",
    "off_track_patience_steps": "otps",
    "no_progress_patience_ticks": "nppt",
    "no_progress_min_ticks": "npmt",
    "off_track_penalty": "otp",
    "lap_time_improvement_bonus": "ltib",
    "lidar_wall_weight": "lww",
    # rocket_league reward params
    "vel_to_ball_weight": "vtb",
    "boost_weight": "bw",
    "touch_bonus": "tb",
    "goal_weight": "gw",
    "concede_penalty": "cp",
    # rocket_league training params
    "tick_skip": "ts",
    # iracing params
    "action_mode": "actm",
    # atari params
    "clip_sign": "csign",
    # behaviour-cloning params
    "bc_target": "bct",
    "bc_player_id": "bcpid",
    "bc_race": "bcrace",
    "bc_step_mul": "bcstm",
    "bc_epochs": "bcep",
    "bc_learning_rate": "bclr",
    "bc_batch_size": "bcbs",
    "bc_ignore_noop": "bcin",
    # curiosity params (issue #24)
    "curiosity_type": "ck",
    "curiosity_weight": "cwgt",
    "curiosity_feature_dim": "cfd",
    "curiosity_hidden_size": "chs",
    "curiosity_lr": "clr",
    "curiosity_beta": "cbeta",
    "curiosity_seed": "csd",
    # ViZDoom (issue #454)
    "frame_skip": "fsk",
    "frame_stack": "fst",
    "frame_height": "fh",
    "frame_width": "fw",
    "terminal_bonus": "tmb",
    "death_penalty": "dp",
    "warm_start_from": "wsf",
    "warm_start_model": "wsm",
    "warm_start_replay_buffer": "wsrb",
}

# ---------------------------------------------------------------------------
# BC warm-start helpers
# ---------------------------------------------------------------------------

# Maps bc_target → frozenset of compatible training policy_type values.
# sc2_genetic and sc2_cmaes share the SC2MultiHeadLinearPolicy weight format
# and are cross-compatible for warm-starting.
_BC_COMPATIBLE_POLICY_TYPES: dict[str, frozenset[str]] = {
    "sc2_genetic": frozenset({"sc2_genetic", "sc2_cmaes"}),
    "sc2_cmaes": frozenset({"sc2_cmaes", "sc2_genetic"}),
    "sc2_reinforce": frozenset({"sc2_reinforce"}),
    "sc2_neural_net": frozenset({"sc2_neural_net"}),
    "sc2_neural_dqn": frozenset({"sc2_neural_dqn"}),
    "sc2_lstm": frozenset({"sc2_lstm"}),
    "sc2_cnn": frozenset({"sc2_cnn"}),
    "epsilon_greedy": frozenset({"epsilon_greedy"}),
    "ucb_q": frozenset({"ucb_q"}),
}


# Per bc_target, the policy settings a clone is built with and so every combo it
# warm-starts must agree on: key -> what a run uses when the key is not set
# (None: the run takes the size from the clone's file, so only a set value counts).
_BC_CLONE_SETTINGS: dict[str, dict[str, Any]] = {
    "sc2_reinforce": {"hidden_sizes": None},
    "sc2_neural_net": {"hidden_sizes": None},
    "sc2_neural_dqn": {"hidden_sizes": None, "dueling": False},
    "sc2_lstm": {"hidden_size": 64},
    "sc2_cmaes": {"covariance": "full"},
    "epsilon_greedy": {"n_bins": DEFAULT_N_BINS},
    "ucb_q": {"n_bins": DEFAULT_N_BINS},
}


def _distinct(values) -> list:
    """The different values among *values* (which may be lists), without None."""
    out: list = []
    for value in values:
        if value is not None and value not in out:
            out.append(value)
    return out


def _combo_setting(training_params: dict[str, Any], key: str, default: Any) -> Any:
    """The value of policy setting *key* that the combo's run gets."""
    # Only a policy that takes the key is bound by it.
    if key == "covariance" and training_params.get("policy_type") != "sc2_cmaes":
        return None
    value = _build_policy_params(training_params).get(key)
    return default if value is None else value


def _spatial_channels(training_params: dict[str, Any]) -> int:
    from games.sc2.bc_adapter import spatial_channels

    return spatial_channels(training_params)


def _clone_mismatches(bc_warmstart_dir: str, bc_target: str, combos: list, names: list[str]) -> list[str]:
    """Combos whose settings differ from those the saved clone was built with."""
    weights = os.path.join(bc_warmstart_dir, "policy_weights.yaml")
    keys = _BC_CLONE_SETTINGS.get(bc_target, {})
    saved: dict[str, Any] = {}
    if keys and os.path.exists(weights):
        with open(weights) as f:
            cfg = yaml.safe_load(f) or {}
        saved = {key: cfg[key] for key in keys if key in cfg}
    errors = []
    # The covariance mode is not in the weights file: the trainer state holds one matrix or the other.
    state = os.path.join(bc_warmstart_dir, "trainer_state.npz")
    if bc_target == "sc2_cmaes" and os.path.exists(state):
        with np.load(state) as data:
            saved["covariance"] = "diagonal" if "C_diag" in data.files else "full"
    for name, combo in zip(names, combos):
        for key, value in saved.items():
            wanted = _combo_setting(combo["training_params"], key, keys[key])
            if wanted is not None and wanted != value:
                errors.append(f"  {name}: {key}={wanted!r}, but the clone was built with {key}={value!r}")
    npz = os.path.join(bc_warmstart_dir, "policy_weights.npz")
    if bc_target == "sc2_cnn" and os.path.exists(npz):
        with np.load(npz) as data:
            channels = int(data["n_channels"]) if "n_channels" in data else None
        for name, combo in zip(names, combos):
            wanted = _spatial_channels(combo["training_params"])
            if channels is not None and wanted != channels:
                errors.append(
                    f"  {name}: {wanted} spatial layer(s), but the clone was built with {channels} channel(s)"
                )
    return errors


def _validate_bc_warmstart_combos(
    bc_warmstart_dir: str,
    combos: list[dict[str, Any]],
    names: list[str],
) -> str:
    """Check every combo's policy_type is compatible with the BC target.

    Reads ``bc_summary.json`` from *bc_warmstart_dir*, then for every
    combo checks that ``policy_type`` is in
    ``_BC_COMPATIBLE_POLICY_TYPES[bc_target]``.  All incompatible combos
    are collected and reported in a single ``ValueError`` so the user can
    fix them all at once.

    Returns the ``bc_target`` string from the summary on success.
    """
    summary_path = os.path.join(bc_warmstart_dir, "bc_summary.json")
    if not os.path.exists(summary_path):
        raise ValueError(
            f"No bc_summary.json found in {bc_warmstart_dir!r}. "
            "Cannot verify policy compatibility. "
            "Run BC pre-training first: python main.py <exp> --game sc2 --bc"
        )
    with open(summary_path) as f:
        summary = json.load(f)
    bc_target = summary.get("bc_target")
    if not bc_target:
        raise ValueError(f"bc_summary.json in {bc_warmstart_dir!r} is missing the 'bc_target' field.")
    if bc_target not in _BC_COMPATIBLE_POLICY_TYPES:
        raise ValueError(
            f"bc_summary.json in {bc_warmstart_dir!r} contains unrecognised bc_target={bc_target!r}. "
            f"Known targets: {sorted(_BC_COMPATIBLE_POLICY_TYPES)}"
        )
    compatible = _BC_COMPATIBLE_POLICY_TYPES[bc_target]
    errors = []
    for name, combo in zip(names, combos):
        t = combo["training_params"]
        policy_type = t.get("policy_type", "sc2_genetic")
        if policy_type not in compatible:
            errors.append(f"  {name}: bc_target={bc_target!r} incompatible with policy_type={policy_type!r}")
    if errors:
        raise ValueError(
            f"BC warm-start (target={bc_target!r}) is incompatible with the following "
            "combo(s):\n" + "\n".join(errors) + f"\nCompatible policy_type values: {sorted(compatible)}"
        )
    if bc_target.startswith(("sc2_", "epsilon_greedy", "ucb_q")):
        from games.sc2.replay_bc import stale_clone_warning

        stale = stale_clone_warning(bc_warmstart_dir)
        if stale:
            logger.warning(stale)
    errors = _clone_mismatches(bc_warmstart_dir, bc_target, combos, names)
    if errors:
        raise ValueError(
            f"The BC clone in {bc_warmstart_dir!r} does not fit these combo(s):\n"
            + "\n".join(errors)
            + "\nGive the grid the clone's settings, or delete that directory (inline 'bc:' section) "
            "or make another clone (--bc-warmstart-dir)."
        )
    logger.info(
        "BC warm-start compatibility check passed: target=%s compatible with all %d combo(s).",
        bc_target,
        len(combos),
    )
    return bc_target


_TABULAR_POLICY_TYPES = ("epsilon_greedy", "ucb_q")


def _experiment_paths(adapter, name: str, t: dict[str, Any], track_override: str | None) -> tuple[str, str, str]:
    """``(experiment_dir, weights_file, reward_config_file)`` of one combo."""
    base_name, param_suffix = _split_grid_run_name(name)
    experiment_dir = adapter.experiment_dir(base_name, t, track_override)
    if param_suffix:
        experiment_dir = f"{experiment_dir}/{param_suffix}"
    return experiment_dir, f"{experiment_dir}/policy_weights.yaml", f"{experiment_dir}/reward_config.yaml"


def _check_combo_qtable(adapter, name: str, t: dict[str, Any], track_override: str | None) -> None:
    """Raise if this combo's folder holds a Q-table that it could not continue.  Writes nothing."""
    if t.get("policy_type") not in _TABULAR_POLICY_TYPES:
        return
    experiment_dir, weights_file, reward_cfg_file = _experiment_paths(adapter, name, t, track_override)
    if not os.path.exists(weights_file):
        return
    params = _build_policy_params(t)
    spec = adapter.build_game_spec(
        name, experiment_dir, weights_file, reward_cfg_file, {**t, "policy_params": params}, track_override
    )
    check_saved_qtable(
        weights_file,
        obs_spec_as_trained(weights_file, spec.obs_spec, spec.former_obs_scales),
        len(spec.discrete_actions),
        params.get("n_bins", DEFAULT_N_BINS),
        params.get("max_states"),
    )


def _check_combo_obs_record(
    adapter, name: str, t: dict[str, Any], track_override: str | None, re_initialize: bool
) -> None:
    """Raise if this combo's saved policy would be continued but its scales cannot be told.  Writes nothing."""
    experiment_dir, weights_file, reward_cfg_file = _experiment_paths(adapter, name, t, track_override)
    record = fingerprint_path(weights_file)
    if not os.path.exists(record):
        return
    try:
        read_record_scales(record)
        return
    except (OSError, ValueError, KeyError, TypeError):
        pass  # a game that keeps former scales refuses such a record
    if re_initialize:
        # Only an SB3 crash checkpoint is still continued then (see starts_over).
        cls = POLICY_REGISTRY.get(t.get("policy_type", "hill_climbing"))
        resumes = getattr(cls, "LOOP_TYPE", None) == "sb3"
        if starts_over(weights_file, io_encoding=None, resumes_checkpoint=resumes):
            return
    t_with_pp = {**t, "policy_params": _build_policy_params(t)}
    spec = adapter.build_game_spec(name, experiment_dir, weights_file, reward_cfg_file, t_with_pp, track_override)
    obs_spec_as_trained(weights_file, spec.obs_spec, getattr(spec, "former_obs_scales", None))


def _check_combo_io_encoding(adapter, name: str, t: dict[str, Any], track_override: str | None) -> None:
    """Raise if this combo's folder holds a policy saved under another encoding.  Writes nothing."""
    experiment_dir, weights_file, reward_cfg_file = _experiment_paths(adapter, name, t, track_override)
    if not has_saved_model(weights_file):
        return
    t_with_pp = {**t, "policy_params": _build_policy_params(t)}
    spec = adapter.build_game_spec(name, experiment_dir, weights_file, reward_cfg_file, t_with_pp, track_override)
    if getattr(spec, "io_encoding", None) is not None:
        check_io_encoding(weights_file, spec.io_encoding)


def _map_combos(
    base_name: str, map_specs: list[dict[str, Any]], reward_spec: dict[str, Any] | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """``(name, training_params)`` of every combo of every map's grid.

    Without *reward_spec* the names lack the swept reward params.
    """
    out = []
    for spec in map_specs:
        combos, varied_keys = _expand_grid(spec, reward_spec or {})
        for combo in combos:
            name = _make_experiment_name(base_name, combo.get("_flat", {}), varied_keys)
            out.append((name, combo["training_params"]))
    return out


def _check_bc_qtable(
    bc_warmstart_dir: str,
    adapter: Any,
    combos: list[tuple[str, dict[str, Any]]],
    track_override: str | None,
) -> None:
    """Refuse a BC Q-table that some combo could not load, before any combo is written.

    Each combo is checked with its own observation spec, action count, ``n_bins``
    and ``max_states``.  *combos* are ``(name, training_params)``.
    """
    weights_file = os.path.join(bc_warmstart_dir, "policy_weights.yaml")
    if not os.path.exists(os.path.join(bc_warmstart_dir, "policy_weights_qtable.npz")):
        return
    refused: dict[str, list[str]] = {}
    for name, t in combos:
        if t.get("policy_type") not in _TABULAR_POLICY_TYPES:
            continue
        experiment_dir, combo_weights, reward_cfg_file = _experiment_paths(adapter, name, t, track_override)
        params = _build_policy_params(t)
        spec = adapter.build_game_spec(
            name, experiment_dir, combo_weights, reward_cfg_file, {**t, "policy_params": dict(params)}, track_override
        )
        try:
            check_saved_qtable(
                weights_file,
                spec.obs_spec,
                len(spec.discrete_actions),
                params.get("n_bins", DEFAULT_N_BINS),
                params.get("max_states"),
            )
        except QTableRefused as exc:
            # The advice for a run's own table (--re-initialize) does not apply to this one.
            refused.setdefault(exc.reason, []).append(f"{t.get('map_name', '')} {name}")
    if refused:
        listed = "\n".join(f"  {', '.join(names)}: {reason}" for reason, names in refused.items())
        raise ValueError(
            f"The BC warm-start table in {bc_warmstart_dir} cannot be used by these combo(s):\n{listed}\n"
            f"To go on, delete {bc_warmstart_dir} to run BC again (inline 'bc:' section) or make another table "
            "(--bc-warmstart-dir), with the combos' observations and settings."
        )


def _loads_clone_by_name(bc_target: str, training_params: dict[str, Any]) -> bool:
    """True if this combo can start from a *bc_target* clone over other observation features.

    The two linear clones write the same champion file, matched by feature name:
    features the clone lacks start at weight zero.  ``sc2_genetic`` reads nothing
    else.  ``sc2_cmaes`` also reads the ``sc2_cmaes`` clone's distribution, which
    has one size: with the default ``fn_subset`` it is dropped with a warning,
    with another the run raises.
    """
    if bc_target not in ("sc2_genetic", "sc2_cmaes"):
        return False
    if bc_target == "sc2_genetic" or training_params.get("policy_type", "sc2_genetic") == "sc2_genetic":
        return True
    from games.sc2.actions import resolve_fn_subset
    from games.sc2.sc2_policies import _BASE_FN_IDS

    return resolve_fn_subset(_build_policy_params(training_params).get("fn_subset")) == _BASE_FN_IDS


def _check_bc_observations(
    bc_obs_spec: Any, bc_target: str, map_specs: list[dict[str, Any]], track_override: str | None
) -> None:
    """Refuse an inline BC whose clone some combo could not load.

    A Q-table needs the same features and scales, any other clone the same number
    of features, except where :func:`_loads_clone_by_name`.
    """
    from games.sc2.adapter import _get_obs_spec

    tabular = bc_target in _TABULAR_POLICY_TYPES

    def observation(spec: Any) -> Any:
        return tuple(zip(spec.names, spec.scales.tolist())) if tabular else spec.dim

    wanted = observation(bc_obs_spec)
    other: list[str] = []
    for name, t in _map_combos("combo", map_specs):
        if _loads_clone_by_name(bc_target, t):
            continue
        map_name = track_override or t.get("map_name", "MoveToBeacon")
        spec = _get_obs_spec(map_name, t.get("obs_spec_preset"), bool(t.get("enable_belief", False)))
        if observation(spec) != wanted:
            other.append(
                f"{map_name} (obs_spec_preset={t.get('obs_spec_preset')}, enable_belief="
                f"{t.get('enable_belief', False)}: {spec.dim} features)"
            )
    if other:
        clone, limit = ("table", "A Q-table") if tabular else ("clone", "Such a clone")
        raise ValueError(
            f"BC would build its {bc_target} {clone} over {bc_obs_spec.dim} features, but the grid has combos with "
            f"another observation: {'; '.join(dict.fromkeys(other))}. {limit} cannot be continued with another "
            "observation. Run one grid per observation, each with its own base_name."
        )


def _check_bc_clone_observations(
    bc_warmstart_dir: str, combos: list[tuple[str, dict[str, Any]]], track_override: str | None
) -> None:
    """Refuse a saved clone over another number of features than some combo has, before any is written.

    For the targets :func:`_check_bc_qtable` does not cover, except where
    :func:`_loads_clone_by_name`.  *combos* are ``(name, training_params)``.
    """
    summary_path = os.path.join(bc_warmstart_dir, "bc_summary.json")
    record = fingerprint_path(os.path.join(bc_warmstart_dir, "policy_weights.yaml"))
    if not (os.path.exists(summary_path) and os.path.exists(record)):
        return  # no summary is refused later; a clone without the record cannot be checked
    with open(summary_path) as f:
        target = json.load(f).get("bc_target")
    if target in _TABULAR_POLICY_TYPES or target not in _BC_COMPATIBLE_POLICY_TYPES:
        return
    from games.sc2.adapter import _get_obs_spec

    with open(record, encoding="utf-8") as f:
        dim = len(json.load(f)["names"])
    other: list[str] = []
    for name, t in combos:
        if t.get("policy_type", "sc2_genetic") not in _BC_COMPATIBLE_POLICY_TYPES[target]:
            continue  # refused for its policy_type
        if _loads_clone_by_name(target, t):
            continue
        map_name = track_override or t.get("map_name", "MoveToBeacon")
        enable_belief = bool(t.get("enable_belief", False))
        spec = _get_obs_spec(map_name, t.get("obs_spec_preset"), enable_belief)
        if spec.dim != dim:
            other.append(
                f"  {map_name} {name}: {spec.dim} features (obs_spec_preset={t.get('obs_spec_preset')}, "
                f"enable_belief={enable_belief})"
            )
    if other:
        raise ValueError(
            f"The BC clone in {bc_warmstart_dir} was built over {dim} features and cannot be used by these "
            "combo(s):\n" + "\n".join(other) + f"\nTo go on, delete {bc_warmstart_dir} to run BC again (inline "
            "'bc:' section) or make another clone (--bc-warmstart-dir), and run one grid per observation."
        )


def _copy_bc_weights(bc_warmstart_dir: str, experiment_dir: str) -> None:
    """Copy BC-trained weight files from *bc_warmstart_dir* into *experiment_dir*.

    Copies ``policy_weights.yaml`` (evolutionary/gradient targets),
    ``policy_weights.npz`` (``sc2_cnn``), ``trainer_state.npz`` (MLP
    gradient targets such as ``sc2_reinforce``), and
    ``policy_weights_qtable.npz`` (tabular targets ``epsilon_greedy`` /
    ``ucb_q``) when they exist in *bc_warmstart_dir*, plus the observation-scale
    record that belongs to them.
    """
    copied = []
    for fname in (
        "policy_weights.yaml",
        "policy_weights.npz",
        "trainer_state.npz",
        "policy_weights_qtable.npz",
    ):
        src = os.path.join(bc_warmstart_dir, fname)
        if os.path.exists(src):
            dst = os.path.join(experiment_dir, fname)
            shutil.copy2(src, dst)
            copied.append(fname)
    if not copied:
        raise FileNotFoundError(
            f"No BC weight files found in {bc_warmstart_dir!r}. "
            "Expected at least policy_weights.yaml or policy_weights.npz."
        )
    # The record must describe the copied weights: never leave the combo's old one.
    src = fingerprint_path(os.path.join(bc_warmstart_dir, "policy_weights.yaml"))
    dst = fingerprint_path(os.path.join(experiment_dir, "policy_weights.yaml"))
    if os.path.exists(src):
        shutil.copy2(src, dst)
    elif os.path.exists(dst):
        os.remove(dst)
    logger.debug("BC warm-start: copied %s → %s", copied, experiment_dir)


# The clone targets whose mark is in the weights file, and those where it is in the trainer state.
_BC_MARKED_WEIGHTS = ("sc2_reinforce", "sc2_neural_net", "sc2_neural_dqn", "epsilon_greedy")
_BC_MARKED_TRAINER_STATE = ("sc2_cmaes", "sc2_lstm", "sc2_cnn")


def _mark_bc_clone(bc_warmstart_dir: str, experiment_dir: str) -> None:
    """Mark a copied clone, so that the combo runs it with its own settings.

    What is marked and why: docs/framework/bc_adapter.md.  Clones made by current
    code carry the mark already; this covers older ones.  Only the staged copy
    of a warm start is marked, never a run's folder; when the BC directory is the
    run's own folder nothing is staged, so an older clone there stays unmarked.
    """
    summary_path = os.path.join(bc_warmstart_dir, "bc_summary.json")
    if not os.path.exists(summary_path):
        return
    with open(summary_path) as f:
        target = json.load(f).get("bc_target")
    state = os.path.join(experiment_dir, "trainer_state.npz")
    if target in _BC_MARKED_TRAINER_STATE and os.path.exists(state):
        mark_clone_trainer_state(state)
    weights = os.path.join(experiment_dir, "policy_weights.yaml")
    if target not in _BC_MARKED_WEIGHTS or not os.path.exists(weights):
        return
    with open(weights) as f:
        if any(line == "bc_clone: true\n" for line in f):
            return
    with open(weights, "a") as f:
        f.write("bc_clone: true\n")


def _bc_file_hashes(bc_warmstart_dir: str) -> dict[str, str]:
    """Name -> SHA-256 of every file a warm start takes from *bc_warmstart_dir*."""
    with tempfile.TemporaryDirectory() as tmp:
        _copy_bc_weights(bc_warmstart_dir, tmp)
        hashes = {}
        for name in sorted(os.listdir(tmp)):
            with open(os.path.join(tmp, name), "rb") as f:
                hashes[name] = hashlib.sha256(f.read()).hexdigest()
    return hashes


def _holds_only(weights_file: str, source_dir: str) -> bool:
    """True if every saved policy file beside *weights_file* is also in *source_dir*, byte for byte.

    The observation-scale record and the BC summary describe no policy, so they are not compared.
    """
    root = os.path.dirname(weights_file)
    record = fingerprint_path(weights_file)
    for path in saved_policy_paths(weights_file):
        if path == record or os.path.basename(path) == "bc_summary.json" or not os.path.lexists(path):
            continue
        source = os.path.join(source_dir, os.path.relpath(path, root))
        if os.path.islink(path) or not os.path.isfile(source) or not filecmp.cmp(path, source, shallow=False):
            return False
    return True


def _is_own_folder(bc_warmstart_dir: str, experiment_dir: str) -> bool:
    return os.path.realpath(bc_warmstart_dir) == os.path.realpath(experiment_dir)


def _own_folder_refusal(bc_warmstart_dir: str) -> str:
    return (
        f"The BC warm-start directory {bc_warmstart_dir} is the folder of a run itself, so --re-initialize "
        "has no separate clone to start it again from. Use a copy of the clone from another folder, or "
        "leave out --bc-warmstart-dir to start from scratch."
    )


def _check_bc_own_folder(
    bc_warmstart_dir: str, adapter: Any, combos: list[tuple[str, dict[str, Any]]], track_override: str | None
) -> None:
    """For ``--re-initialize``: refuse a BC directory that is a combo's own folder, before any is written.

    *combos* are ``(name, training_params)``.
    """
    for name, t in combos:
        if _is_own_folder(bc_warmstart_dir, _experiment_paths(adapter, name, t, track_override)[0]):
            raise ValueError(_own_folder_refusal(bc_warmstart_dir))


def _unmarked_gradient_clone(experiment_dir: str) -> bool:
    """True if the folder may hold an SC2 gradient clone saved without the ``bc_clone`` mark."""
    summary_path = os.path.join(experiment_dir, "bc_summary.json")
    weights = os.path.join(experiment_dir, "policy_weights.yaml")
    if not (os.path.exists(summary_path) and os.path.exists(weights)):
        return False
    with open(summary_path) as f:
        target = json.load(f).get("bc_target")
    if target not in ("sc2_reinforce", "sc2_neural_dqn"):
        return False
    with open(weights) as f:
        return not any(line == "bc_clone: true\n" for line in f)


@contextlib.contextmanager
def _warm_started(game_spec: Any, bc_warmstart_dir: str | None, re_initialize: bool) -> Iterator[Any]:
    """*game_spec* for a combination's run, set to start from the BC weights if it should.

    A folder that has training progress of its own (any saved policy file that
    is not byte for byte one of the BC files) is resumed, not warm-started
    again, unless *re_initialize*.  Nothing in the folder is touched here:
    ``train_rl`` builds the policy from a staged copy, and moves the old policy
    and installs the BC files only once nothing can refuse the run.

    A *bc_warmstart_dir* that is the combination's own folder holds no separate
    clone: the folder is resumed, and *re_initialize* is refused (issue #728).
    """
    if bc_warmstart_dir is None:
        yield game_spec
        return
    weights_file = game_spec.weights_file
    experiment_dir = os.path.dirname(weights_file)
    if _is_own_folder(bc_warmstart_dir, experiment_dir):
        if re_initialize:  # main() has refused it already; a worker started by hand has not
            raise ValueError(_own_folder_refusal(bc_warmstart_dir))
        note = ""
        if _unmarked_gradient_clone(experiment_dir):
            note = (
                " Its clone has no bc_clone mark: one made by an older version keeps its own hyperparameters "
                "(learning rate included) instead of this run's. Running BC again, or a copy of the clone in another "
                "folder, avoids that."
            )
        logger.warning(
            "BC warm start ignored for %s: the directory is this run's own folder, which is resumed as it is.%s",
            experiment_dir,
            note,
        )
        yield game_spec
        return
    with tempfile.TemporaryDirectory(prefix="gamer-ai-bc-") as staged:
        # A copy: *bc_warmstart_dir* may be inside the combination's own folder.
        _copy_bc_weights(bc_warmstart_dir, staged)
        _mark_bc_clone(bc_warmstart_dir, staged)
        # Progress of its own: neither the clone as copied nor as marked here.
        untrained = _holds_only(weights_file, staged) or _holds_only(weights_file, bc_warmstart_dir)
        if not re_initialize and not untrained:
            # Expected when a run under a budget is continued; otherwise the user may not know.
            budget = (
                RunBudget(os.path.join(experiment_dir, "run_progress.json")) if RunBudget.from_env().active else None
            )
            logger.log(
                logging.INFO if budget is not None and budget.done else logging.WARNING,
                "BC warm start skipped for %s: the run already has progress of its own and is resumed "
                "(--re-initialize starts it again from the BC weights).",
                experiment_dir,
            )
            yield game_spec
            return
        warm_start = WarmStart(
            os.path.join(staged, "policy_weights.yaml"), partial(_copy_bc_weights, staged, experiment_dir)
        )
        try:
            yield dataclasses.replace(game_spec, warm_start=warm_start)
        except QTableRefused as exc:
            # The table was read from the staged copy, which is gone by the time anyone reads this.
            raise ValueError(
                f"{exc.reason.replace(staged, bc_warmstart_dir)} This is the BC warm-start table from "
                f"{bc_warmstart_dir}: make it again with this combination's observation and settings."
            ) from exc


def _inline_clone_settings(bc_cfg: dict[str, Any], bc_target: str, training_spec: dict[str, Any]) -> dict[str, Any]:
    """The settings to build the inline clone with, taken from the grid's combos.

    There is one clone for the whole grid, so a setting of it that the grid
    varies, or that ``bc:`` contradicts, is refused.
    """
    combos, _ = _expand_grid(training_spec, {})
    params = [combo["training_params"] for combo in combos]
    given: dict[str, Any] = {key: bc_cfg.get(key) for key in ("hidden_sizes", "n_bins", "covariance", "dueling")}
    given["hidden_size"] = (
        bc_cfg.get("bc_lstm_hidden_size") or bc_cfg.get("lstm_hidden_size") or bc_cfg.get("hidden_size")
    )
    found = {
        key: _distinct([given[key], *(_combo_setting(t, key, default) for t in params)])
        for key, default in _BC_CLONE_SETTINGS.get(bc_target, {}).items()
    }
    if bc_target == "sc2_cnn":
        found["n_channels"] = _distinct([bc_cfg.get("n_channels"), *map(_spatial_channels, params)])
        if found["n_channels"] == [0]:
            raise ValueError("sc2_cnn requires at least one spatial layer.  Set screen_layers in training_params.")
    for key, values in found.items():
        if len(values) > 1:
            raise ValueError(
                f"The grid has one BC clone, but {key} differs between its combos or its 'bc:' section: "
                f"{', '.join(map(repr, values))}. Run one grid per value, each with its own base_name."
            )
    settings = {key: values[0] for key, values in found.items() if values}
    if bc_target == "sc2_neural_dqn":
        # Each combo keeps the newest demonstrations its own buffer holds: fill the largest.
        settings["replay_buffer_size"] = max(_combo_setting(t, "replay_buffer_size", 50_000) for t in params)
    # Recorded in the clone and loaded by every combo, so one race or none.
    races = _distinct(t.get("agent_race", "random") for t in params)
    settings["agent_race"] = races[0] if len(races) == 1 else "random"
    return settings


def _run_inline_bc(
    bc_cfg: dict[str, Any],
    adapter: Any,
    base_name: str,
    training_spec: dict[str, Any],
    track_override: str | None,
    game_name: str,
    map_specs: list[dict[str, Any]] | None = None,
) -> str:
    """Run BC pre-training from the grid config ``bc:`` section.

    Creates a shared ``<base_name>__bc_warmstart`` experiment directory
    adjacent to the grid experiments.  If that directory already contains
    ``policy_weights.yaml`` (or ``policy_weights.npz`` for ``sc2_cnn``) and
    ``bc_summary.json`` the BC step is skipped,
    so restarting a grid run after an interruption is cheap.

    Returns the path to the BC experiment directory.

    Raises ``ValueError`` if *game_name* is not ``"sc2"`` or ``bc.replay_dir``
    is missing.  Raises ``SystemExit`` when the SC2/PySC2 stack cannot be
    imported.
    """
    if game_name != "sc2":
        raise ValueError(
            f"Inline BC pre-training (grid config 'bc:' section) is only supported for game='sc2', got {game_name!r}."
        )
    try:
        from games.sc2.adapter import _get_obs_spec
        from games.sc2.replay_bc import run as bc_run
    except ImportError as exc:
        raise SystemExit(f"Cannot import SC2 BC dependencies: {exc}\nInstall with: poetry install --with sc2") from exc

    replay_dir = bc_cfg.get("replay_dir") or bc_cfg.get("bc_replay_dir")
    if not replay_dir:
        raise ValueError("Grid config 'bc.replay_dir' is required when a 'bc:' section is present.")

    # Build obs_spec from the base training spec (before grid expansion).
    map_name = training_spec.get("map_name", "MoveToBeacon")
    obs_spec_preset = training_spec.get("obs_spec_preset")
    # A one-item list is a value, not "on"; a sweep of both is refused below where the clone cannot serve it.
    belief = training_spec.get("enable_belief", False)
    enable_belief = any(belief) if isinstance(belief, list) else bool(belief)
    obs_spec = _get_obs_spec(map_name, obs_spec_preset, enable_belief)
    if "unit_present" in obs_spec.names:  # as SC2BCAdapter: a linear clone does not fit per-unit weights
        raise ValueError("SC2 BC does not support obs_spec_preset per_unit.")

    # BC experiment dir is a sibling of the per-combo experiment dirs.
    listed_in_spec = bool(training_spec.get("policy_type"))
    listed = training_spec.get("policy_type") or "sc2_genetic"
    policy_types = _distinct(listed if isinstance(listed, list) else [listed]) or ["sc2_genetic"]

    def serves_all(target: str) -> bool:
        return all(p in _BC_COMPATIBLE_POLICY_TYPES.get(target, ()) for p in policy_types)

    bc_target = bc_cfg.get("bc_target") or bc_cfg.get("target") or training_spec.get("bc_target")
    bc_target = bc_target or next((p for p in policy_types if serves_all(p)), None)
    summary_root = adapter.experiment_dir_root({**training_spec, "policy_type": policy_types[0]}, track_override)
    bc_dir = os.path.join(summary_root, f"{base_name}__bc_warmstart")

    # Skip if already completed.  sc2_cnn saves policy_weights.npz instead of
    # policy_weights.yaml, so accept either file alongside bc_summary.json.
    bc_summary_path = os.path.join(bc_dir, "bc_summary.json")
    weights_yaml = os.path.join(bc_dir, "policy_weights.yaml")
    weights_npz = os.path.join(bc_dir, "policy_weights.npz")
    if os.path.exists(bc_summary_path) and (os.path.exists(weights_yaml) or os.path.exists(weights_npz)):
        logger.info(
            "BC warm-start already exists at %s — skipping re-run. Delete %s to force a fresh BC run.",
            bc_dir,
            bc_dir,
        )
        return bc_dir

    # Before anything is written: this refuses a grid that one clone cannot serve.
    # A spec without policy_type is left to the combo check that follows the BC step.
    unserved = listed_in_spec and bc_target in _BC_COMPATIBLE_POLICY_TYPES and not serves_all(bc_target)
    if bc_target is None or unserved:
        clone_name = "no target can" if bc_target is None else f"a {bc_target!r} clone cannot"
        raise ValueError(
            f"The grid has one BC clone, and {clone_name} serve all of policy_type "
            f"{', '.join(map(repr, policy_types))}. Run one grid per policy_type, each with its own base_name, "
            "or set a bc_target that every one of them can load."
        )
    clone = _inline_clone_settings(bc_cfg, bc_target, training_spec)
    _check_bc_observations(obs_spec, bc_target, map_specs or [training_spec], track_override)
    os.makedirs(bc_dir, exist_ok=True)

    # Resolve BC options; bc_cfg keys take precedence over training_spec fallbacks.
    player_id: str | int = bc_cfg.get("player_id") or bc_cfg.get("bc_player_id", "winner")
    if player_id in ("1", "2"):
        player_id = int(player_id)
    race = bc_cfg.get("race") or bc_cfg.get("bc_race", "any")
    max_replays = bc_cfg.get("max_replays") or bc_cfg.get("bc_max_replays")
    step_mul = bc_cfg.get("step_mul") or bc_cfg.get("bc_step_mul") or training_spec.get("step_mul", 1)
    screen_size = bc_cfg.get("screen_size") or training_spec.get("screen_size", 64)
    minimap_size = bc_cfg.get("minimap_size") or training_spec.get("minimap_size", 64)
    bc_epochs = bc_cfg.get("bc_epochs") or bc_cfg.get("epochs", 10)
    bc_lr = bc_cfg.get("bc_learning_rate") or bc_cfg.get("learning_rate", 1e-3)
    bc_batch = bc_cfg.get("bc_batch_size") or bc_cfg.get("batch_size", 256)
    # bc_ignore_noop may legitimately be False, so don't use `or`.
    if "bc_ignore_noop" in bc_cfg:
        bc_ignore_noop = bool(bc_cfg["bc_ignore_noop"])
    elif "ignore_noop" in bc_cfg:
        bc_ignore_noop = bool(bc_cfg["ignore_noop"])
    else:
        bc_ignore_noop = True

    logger.info(
        "=== Inline BC pre-training (target=%s, replay_dir=%s) ===",
        bc_target,
        replay_dir,
    )
    bc_run(
        replay_dir,
        bc_dir,
        obs_spec,
        target=bc_target,
        player_id=player_id,
        race=race,
        max_replays=max_replays,
        step_mul=step_mul,
        screen_size=screen_size,
        minimap_size=minimap_size,
        bc_epochs=bc_epochs,
        bc_learning_rate=bc_lr,
        bc_batch_size=bc_batch,
        bc_ignore_noop=bc_ignore_noop,
        seed=bc_cfg.get("seed"),
        n_channels=clone.get("n_channels", 1),
        n_bins=clone.get("n_bins", DEFAULT_N_BINS),
        bc_lstm_hidden_size=clone.get("hidden_size", 64),
        hidden_sizes=clone.get("hidden_sizes"),
        covariance=clone.get("covariance", "full"),
        agent_race=clone["agent_race"],
        replay_buffer_size=clone.get("replay_buffer_size"),
        dueling=clone.get("dueling", False),
        fn_subset=(training_spec.get("policy_params") or {}).get("fn_subset"),
    )
    logger.info("=== Inline BC pre-training complete → %s ===", bc_dir)
    return bc_dir


def _fmt_value(v: Any) -> str:
    """Format a param value for use in a directory name.

    - Integers: plain digits (50 → '50')
    - Floats: strip trailing zeros; replace leading '-' with 'n' (−0.1 → 'n0.1')
    - Others: str()
    """
    if isinstance(v, float):
        s = f"{v:g}"  # e.g. '10', '-0.1', '0.05'
        s = s.replace("-", "n")
        return s
    if isinstance(v, int):
        return str(v)
    return str(v).replace("-", "n")


def _make_experiment_name(base_name: str, combo: dict[str, Any], varied_keys: list[str]) -> str:
    """Build experiment name from base + only the varied param values."""
    parts = [base_name]
    for key in varied_keys:
        abbrev = _ABBREV.get(key, key)
        parts.append(f"{abbrev}{_fmt_value(combo[key])}")
    return "__".join(parts)


def _split_grid_run_name(name: str) -> tuple[str, str | None]:
    """Split ``<base>__<param1>__...`` into (base, ``param1__...``)."""
    if "__" not in name:
        return name, None
    base, suffix = name.split("__", 1)
    return base, suffix


# ---------------------------------------------------------------------------
# Config loading and grid expansion
# ---------------------------------------------------------------------------


def _load_grid_config(
    path: str,
) -> tuple[str, str, str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load grid config YAML.

    Returns ``(base_name, game, track, training_spec, reward_spec, distribute_cfg, bc_cfg)``.
    *bc_cfg* is the optional ``bc:`` section used for inline BC pre-training; it is
    an empty dict when the section is absent.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base_name = cfg.get("base_name", "gs")
    game = cfg.get("game", "tmnf")
    track = cfg.get("track", None)
    training_spec = cfg.get("training_params", {})
    reward_spec = cfg.get("reward_params", {})
    distribute_cfg = cfg.get("distribute", {})
    bc_cfg = cfg.get("bc", {})
    return base_name, game, track, training_spec, reward_spec, distribute_cfg, bc_cfg


# training_params whose value is itself a list, read only from the top level (not
# from policy_params): a flat list is the value, a list of lists sweeps over sets.
_LIST_VALUED_KEYS = ("screen_layers", "minimap_layers")


def _is_sweep(key: str, val: Any) -> bool:
    """True if the grid varies *key* over the items of *val*."""
    if not isinstance(val, list):
        return False
    return key not in _LIST_VALUED_KEYS or any(isinstance(v, list) for v in val)


def _expand_grid(training_spec: dict[str, Any], reward_spec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Expand all list-valued params into a Cartesian product
    (``_LIST_VALUED_KEYS`` only when given a list of lists).
    Each element of the returned list is a flat dict:
        {"training_params": {...}, "reward_params": {...}}
    Also returns the list of varied keys (in order) for name generation.
    """
    # Collect axes: (key, [values], "training"|"reward")
    axes = []
    for key, val in training_spec.items():
        if _is_sweep(key, val):
            axes.append((key, val, "training"))
    for key, val in reward_spec.items():
        if isinstance(val, list):
            axes.append((key, val, "reward"))

    if not axes:
        # No variation — single run with fixed values
        return [{"training_params": dict(training_spec), "reward_params": dict(reward_spec)}], []

    varied_keys = [a[0] for a in axes]
    value_lists = [a[1] for a in axes]
    sources = [a[2] for a in axes]

    combos = []
    for combo_values in itertools.product(*value_lists):
        t_params = dict(training_spec)
        r_params = dict(reward_spec)
        flat = {}
        for key, val, src in zip(varied_keys, combo_values, sources):
            flat[key] = val
            if src == "training":
                t_params[key] = val
            else:
                r_params[key] = val
        combos.append({"training_params": t_params, "reward_params": r_params, "_flat": flat})

    return combos, varied_keys


# Map-axis keys: list values for these keys are treated as the outer search
# axis — all inner-param combos for each map run before the next map starts,
# and each map gets its own separate analytics summary.
_MAP_AXIS_KEYS = ("map_name", "track")


def _extract_map_axis(training_spec: dict[str, Any]) -> tuple[str | None, list | None]:
    """Return (key, values) if a map-axis key has a list value, else (None, None).

    Raises ``ValueError`` for ambiguous or degenerate configs:
      * more than one map-axis key (``map_name`` / ``track``) is list-valued, or
      * the chosen map-axis list is empty.
    """
    list_keys = [key for key in _MAP_AXIS_KEYS if isinstance(training_spec.get(key), list)]
    if not list_keys:
        return None, None
    if len(list_keys) > 1:
        raise ValueError(
            "Multiple map-axis keys are list-valued in training_params "
            f"({', '.join(list_keys)}); set exactly one of {_MAP_AXIS_KEYS} to a list."
        )
    key = list_keys[0]
    values = training_spec[key]
    if not values:
        raise ValueError(f"Map-axis key '{key}' is an empty list; provide at least one map/track value.")
    return key, values


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _check_saved_linear_weights(weights_file: str, t: dict[str, Any]) -> None:
    """Raise if saved linear weights do not fit this combo's output options."""
    if t.get("policy_type", "hill_climbing") not in ("hill_climbing", "genetic", "cmaes"):
        return
    if not os.path.exists(weights_file):
        return
    with open(weights_file) as f:
        cfg = yaml.safe_load(f)
    if isinstance(cfg, dict) and cfg:
        params = _build_policy_params(t)
        asked = {k: bool(params.get(k, False)) for k in LINEAR_OUTPUT_KEYS}
        check_linear_output(cfg, **asked, source=weights_file)


def _check_saved_cnn_champion(weights_file: str, t: dict[str, Any], track_override: str | None) -> None:
    """Raise if a saved ``sc2_cnn`` champion does not fit this combo's input layers."""
    npz = weights_file.replace(".yaml", ".npz")
    if t.get("policy_type") != "sc2_cnn" or not os.path.exists(npz):
        return
    from games.sc2.adapter import _get_obs_spec

    map_name = track_override or t.get("map_name", "MoveToBeacon")
    spec = _get_obs_spec(map_name, t.get("obs_spec_preset"), t.get("enable_belief", False))
    with np.load(npz) as data:
        saved = {key: int(data[key]) for key in ("n_channels", "obs_dim") if key in data.files}
    asked = {"n_channels": _spatial_channels(t), "obs_dim": spec.dim}
    wrong = ", ".join(f"{key} {value}, here {asked[key]}" for key, value in saved.items() if asked[key] != value)
    if wrong:
        raise ValueError(
            f"{npz} was saved with {wrong}: it was made with other screen_layers, minimap_layers or observation "
            "settings than this combo has. Restore those, use another base_name, or pass --re-initialize."
        )


def _setup_experiment_dir(
    adapter,
    name: str,
    t: dict[str, Any],
    r: dict[str, Any],
    track_override: str | None,
    keep_weights: bool = True,
) -> tuple[str, str, str]:
    """Create experiment dir, write config files. Returns (experiment_dir, weights_file, reward_cfg_file)."""
    experiment_dir, weights_file, reward_cfg_file = _experiment_paths(adapter, name, t, track_override)
    training_params_file = f"{experiment_dir}/training_params.yaml"

    os.makedirs(experiment_dir, exist_ok=True)
    # Before the config files are overwritten: an old folder must stay as it was.
    _check_combo_obs_record(adapter, name, t, track_override, not keep_weights)
    if keep_weights:
        _check_combo_io_encoding(adapter, name, t, track_override)
        _check_saved_linear_weights(weights_file, t)
        _check_saved_cnn_champion(weights_file, t, track_override)
        _check_combo_qtable(adapter, name, t, track_override)

    reward_master = os.path.join(adapter.config_dir, "reward_config.yaml")
    with open(reward_master) as f:
        reward_cfg = yaml.safe_load(f) or {}
    reward_cfg.update(r)
    adapter.decorate_reward_cfg(reward_cfg, t, track_override)
    with open(reward_cfg_file, "w") as f:
        yaml.dump(reward_cfg, f, default_flow_style=False, sort_keys=False)
    with open(training_params_file, "w") as f:
        yaml.dump(saved_training_params(t), f, default_flow_style=False, sort_keys=False)

    return experiment_dir, weights_file, reward_cfg_file


def _run_local(
    adapter,
    combos: list[dict[str, Any]],
    names: list[str],
    track_override: str | None,
    no_interrupt: bool,
    re_initialize: bool,
    bc_warmstart_dir: str | None = None,
) -> list[tuple[str, Any]]:
    """Run all combos sequentially on this machine. Returns list of (name, ExperimentData)."""
    from framework.analytics import save_experiment_data_json

    all_runs = []
    n = len(combos)
    for i, (combo, name) in enumerate(zip(combos, names), 1):
        t = combo["training_params"]
        r = combo["reward_params"]
        logger.info("=== Run %d/%d: %s ===", i, n, name)

        experiment_dir, weights_file, reward_cfg_file = _setup_experiment_dir(
            adapter, name, t, r, track_override, keep_weights=not re_initialize
        )

        # Merge promoted policy params so grid axes like `epsilon: [0.5, 1.0]` work.
        t_with_pp = dict(t)
        t_with_pp["policy_params"] = _build_policy_params(t)

        game_spec = adapter.build_game_spec(
            name,
            experiment_dir,
            weights_file,
            reward_cfg_file,
            t_with_pp,
            track_override,
        )
        with _warm_started(game_spec, bc_warmstart_dir, re_initialize) as spec:
            data = train_rl(
                game=spec,
                config=RunConfig.from_training_params(t_with_pp),
                probe=adapter.build_probe(t_with_pp),
                warmup=adapter.build_warmup(t_with_pp),
                no_interrupt=no_interrupt or i > 1,
                re_initialize=re_initialize,
            )

        save_experiment_data_json(data, results_dir=f"{experiment_dir}/results")
        all_runs.append((name, data))
        best = max((s.reward for s in data.greedy_sims), default=float("-inf"))
        logger.info("[%d/%d] %s  best_reward=%+.1f", i, n, name, best)
        sleep(10)  # brief pause between runs to avoid overwhelming the system

    return all_runs


def _run_distributed(
    adapter,
    combos: list[dict[str, Any]],
    names: list[str],
    track_override: str | None,
    token: str,
    port: int,
    heartbeat_timeout: float,
    bind_host: str,
    allow_non_lan: bool,
    game_name: str,
    monitor_username: str,
    monitor_password: str,
    local_workers: int = 1,
    local_worker_start_stagger_s: float = 5.0,
    no_interrupt: bool = False,
    re_initialize: bool = False,
    bc_warmstart_dir: str | None = None,
    max_attempts: int = 3,
    refusal_timeout: float = 600.0,
    worker_idle_timeout: float | None = None,
) -> list[tuple[str, Any]]:
    """Start coordinator, write local config files, block until all results arrive.

    Raises ``RuntimeError`` if no worker is left to finish the grid (what did finish
    is saved first) or if every combination failed.
    """

    # The workers apply the warm start, each once its own run has passed its checks.
    bc_files = None
    if bc_warmstart_dir is not None:
        bc_files = _bc_file_hashes(bc_warmstart_dir)  # also fails now, not in every worker
        bc_warmstart_dir = os.path.abspath(bc_warmstart_dir)

    # Build ComboSpec list and write local experiment dirs so reward_config_file
    # resolves on this machine when save_grid_summary reads it.
    combo_specs = []
    for combo, name in zip(combos, names):
        t = combo["training_params"]
        r = combo["reward_params"]
        experiment_dir, _, _ = _setup_experiment_dir(
            adapter, name, t, r, track_override, keep_weights=not re_initialize
        )
        combo_specs.append(
            ComboSpec(
                name=name,
                # The override itself, as in _run_local: the worker hands it to the adapter,
                # which resolves the track/map from it and training_params. A label such as
                # sc2_<Map> here would be taken for the map's name.
                track=track_override or "",
                label=adapter.track_label(t, track_override),
                training_params=t,
                reward_params=r,
                game=game_name,
                bc_files=bc_files,
            )
        )

    worker_procs: list[subprocess.Popen] = []

    def local_workers_running() -> bool | None:
        if not worker_procs:
            return None
        return any(proc.poll() is None for proc in worker_procs)

    coord = Coordinator(
        combo_specs,
        token=token,
        port=port,
        heartbeat_timeout=heartbeat_timeout,
        bind_host=bind_host,
        allow_non_lan=allow_non_lan,
        monitor_username=monitor_username,
        monitor_password=monitor_password,
        max_attempts=max_attempts,
        refusal_timeout=refusal_timeout,
        worker_idle_timeout=worker_idle_timeout,
        local_workers_running=local_workers_running,
        local_worker_ids=frozenset(f"local-{i + 1}" for i in range(local_workers)),
    )
    no_workers: str | None = None
    try:
        coord.start()
        local_worker_host = bind_host
        if bind_host in ("", "0.0.0.0", "::"):
            local_worker_host = "127.0.0.1"
        worker_procs = _launch_local_workers(
            coordinator_host=local_worker_host,
            coordinator_port=coord.port,
            token=token,
            game_name=game_name,
            local_workers=local_workers,
            no_interrupt=no_interrupt,
            re_initialize=re_initialize,
            bc_warmstart_dir=bc_warmstart_dir,
            start_stagger_s=local_worker_start_stagger_s,
        )
        logger.info(
            "Coordinator ready on port %d — start workers with:\n"
            "  python -m distributed.worker --coordinator http://<this-host>:%d --token <token>%s",
            coord.port,
            coord.port,
            "" if bc_warmstart_dir is None else f" --bc-warmstart-dir <copy of {bc_warmstart_dir}>",
        )
        try:
            raw_runs = coord.wait_for_all()
        except NoWorkersError as exc:
            no_workers = "\n".join([str(exc), *_local_worker_report(worker_procs)])
            raw_runs = coord.results()
        for failed_name, reason in coord.failed_runs().items():
            logger.error("Combo %s was given up on and is missing from the results: %s", failed_name, reason)
    finally:
        _stop_local_workers(worker_procs)
        coord.stop()

    failed = coord.failed_runs()
    if failed and not raw_runs and no_workers is None:
        raise RuntimeError(
            f"All {len(failed)} combination(s) failed, so there are no "
            f"results to summarise. Reason(s): {'; '.join(dict.fromkeys(failed.values()))}"
        )

    # Override reward_config_file to the local path written above, then save results.
    all_runs = []
    for name, data in raw_runs:
        base_name, param_suffix = _split_grid_run_name(name)
        experiment_dir = adapter.experiment_dir(base_name, data.training_params, track_override)
        if param_suffix:
            experiment_dir = f"{experiment_dir}/{param_suffix}"
        data.reward_config_file = f"{experiment_dir}/reward_config.yaml"
        data.weights_file = f"{experiment_dir}/policy_weights.yaml"
        game_spec = adapter.build_game_spec(
            name,
            experiment_dir,
            data.weights_file,
            data.reward_config_file,
            data.training_params,
            track_override,
        )
        if game_spec.save_results_fn is not None:
            game_spec.save_results_fn(data, results_dir=f"{experiment_dir}/results")
        from framework.analytics import save_experiment_data_json

        save_experiment_data_json(data, results_dir=f"{experiment_dir}/results")
        all_runs.append((name, data))

    if no_workers is not None:
        raise RuntimeError(no_workers)
    return all_runs


#: Lines of a local worker's stderr kept for the message when it exits early.
_WORKER_TAIL_LINES = 20
_WORKER_TAIL_LINE_CHARS = 500


class _StderrTail(threading.Thread):
    """Passes a worker's stderr on to ours as it arrives and keeps its last lines."""

    def __init__(self, pipe: Any) -> None:
        super().__init__(daemon=True, name="worker-stderr")
        self._pipe = pipe
        self._lines: deque[bytes] = deque(maxlen=_WORKER_TAIL_LINES)
        self._partial = b""
        self._lock = threading.Lock()

    def run(self) -> None:
        while chunk := self._pipe.read1(4096):
            try:
                sys.stderr.buffer.write(chunk)
                sys.stderr.buffer.flush()
            except Exception:  # keep draining, or the worker blocks on a full pipe
                pass
            with self._lock:
                *lines, partial = (self._partial + chunk).split(b"\n")
                self._lines.extend(line[-_WORKER_TAIL_LINE_CHARS:] for line in lines)
                self._partial = partial[-_WORKER_TAIL_LINE_CHARS:]
        self._pipe.close()

    def text(self) -> str:
        with self._lock:
            lines = [*self._lines, self._partial]
        return "\n".join(f"    {line.decode(errors='replace').rstrip()}" for line in lines if line.strip())


def _local_worker_report(worker_procs: list[subprocess.Popen]) -> list[str]:
    """Exit code and last stderr lines of each local worker."""
    report = []
    for i, proc in enumerate(worker_procs, 1):
        tail = getattr(proc, "stderr_tail", None)
        if tail is not None:
            tail.join(2.0)  # a process it started may still hold the pipe open
        output = tail.text() if tail is not None else ""
        report.append(f"local-{i}: exit code {proc.poll()}" + (f", last output:\n{output}" if output else ""))
    return report


def _launch_local_workers(
    coordinator_host: str,
    coordinator_port: int,
    token: str,
    game_name: str,
    local_workers: int,
    no_interrupt: bool,
    re_initialize: bool,
    start_stagger_s: float = 5.0,
    bc_warmstart_dir: str | None = None,
) -> list[subprocess.Popen]:
    """Start local worker subprocesses for distributed mode.

    ``coordinator_host`` is the host/IP embedded in the worker
    ``--coordinator`` URL.

    ``start_stagger_s`` introduces a cascading delay between consecutive
    worker launches (issue #254): the first worker starts immediately,
    the second waits ``start_stagger_s`` seconds, the third waits another
    ``start_stagger_s`` seconds, and so on.  This prevents the SC2 binaries
    spawned by each worker from racing to read the same ``.SC2Map`` file
    on disk at the same instant, which can fail with a "map not found"
    error when several PySC2 instances boot simultaneously.  Set to ``0``
    to disable.
    """
    if local_workers <= 0:
        return []

    coordinator_url = f"http://{coordinator_host}:{coordinator_port}"
    procs: list[subprocess.Popen] = []
    logger.info(
        "Launching %d local worker process(es) for game=%s at %s (stagger=%.1fs)",
        local_workers,
        game_name,
        coordinator_url,
        start_stagger_s,
    )
    try:
        for i in range(local_workers):
            cmd = [
                sys.executable,
                "-m",
                "distributed.worker",
                "--coordinator",
                coordinator_url,
                "--token",
                token,
                "--game",
                game_name,
                "--worker-id",
                f"local-{i + 1}",
            ]
            if no_interrupt:
                cmd.append("--no-interrupt")
            if re_initialize:
                cmd.append("--re-initialize")
            if bc_warmstart_dir is not None:
                cmd += ["--bc-warmstart-dir", bc_warmstart_dir]
            proc = subprocess.Popen(cmd, stderr=subprocess.PIPE)
            if getattr(proc, "stderr", None) is not None:
                proc.stderr_tail = _StderrTail(proc.stderr)
                proc.stderr_tail.start()
            procs.append(proc)
            if i < local_workers - 1 and start_stagger_s > 0:
                sleep(start_stagger_s)
    except Exception:
        _stop_local_workers(procs)
        raise
    return procs


def _parse_non_negative_int(value: Any, source_name: str) -> int:
    """Parse *value* as an int >= 0, raising ValueError with source context."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source_name} must be an integer >= 0") from exc
    if parsed < 0:
        raise ValueError(f"{source_name} must be >= 0")
    return parsed


def _stop_local_workers(worker_procs: list[subprocess.Popen]) -> None:
    """Best-effort cleanup for local worker subprocesses."""
    for proc in worker_procs:
        try:
            if proc.poll() is not None:
                continue
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        except Exception as exc:
            logger.debug("Failed to stop local worker pid=%s: %s", proc.pid, exc)


def _consolidate(
    experiment_dirs: list[str],
    summary_name: str,
    summary_dir: str | None,
) -> None:
    """Load experiment data from *experiment_dirs* and produce a combined summary."""
    from framework.analytics import infer_varied_summary_keys, load_experiment_data

    all_runs: list[tuple[str, Any]] = []
    for d in experiment_dirs:
        try:
            data = load_experiment_data(d)
        except FileNotFoundError:
            logger.error(
                "No experiment_data.json found in %s/results/ — skipping. "
                "(Was this experiment run with a version that saves experiment_data.json?)",
                d,
            )
            continue
        all_runs.append((data.experiment_name, data))
        best = max((s.reward for s in data.greedy_sims), default=float("-inf"))
        logger.info("  Loaded %-50s  best_reward=%+.1f", data.experiment_name, best)

    if not all_runs:
        logger.error("No experiment data loaded — nothing to consolidate.")
        return

    varied_keys = infer_varied_summary_keys(all_runs)

    # Determine summary output dir
    if summary_dir is None:
        # Place summary next to the experiment dirs (common parent)
        parent = os.path.commonpath(experiment_dirs)
        summary_dir = os.path.join(parent, f"{summary_name}__summary")

    logger.info("Consolidating %d experiment(s) into %s", len(all_runs), summary_dir)
    from framework.analytics import save_grid_summary

    save_grid_summary(all_runs, varied_keys, summary_dir, summary_name)
    logger.info("Summary report: %s/summary.md", summary_dir)


def _run_map_grid(
    adapter: Any,
    base_name: str,
    game_name: str,
    training_spec: dict[str, Any],
    reward_spec: dict[str, Any],
    track_override: str | None,
    no_interrupt: bool,
    re_initialize: bool,
    live_gui: bool,
    log_stats_every: int | None,
    bc_warmstart_dir: str | None,
    distribute: bool,
    distribute_kwargs: dict[str, Any],
) -> None:
    """Run one complete grid search for a single fixed map/track value.

    Called once per map value when ``map_name`` or ``track`` is a list in the
    grid config (multi-map mode), or once for the whole grid in single-map mode.
    Each call produces its own experiment directories and analytics summary.
    """
    combos, varied_keys = _expand_grid(training_spec, reward_spec)

    if live_gui:
        for combo in combos:
            combo["training_params"]["live_gui"] = True
    if log_stats_every is not None:
        for combo in combos:
            combo["training_params"]["log_stats_every_n_sims"] = log_stats_every

    n = len(combos)
    logger.info("  Grid search:       %d combination(s)", n)
    logger.info("  Base name:         %s", base_name)
    logger.info("  Game:              %s", game_name)
    logger.info("  Track override:    %s", track_override or "(default)")
    logger.info("  Training config:")
    for k, v in training_spec.items():
        logger.info("    %s: %s", k, v)
    logger.info("  Reward config:")
    for k, v in reward_spec.items():
        logger.info("    %s: %s", k, v)
    if varied_keys:
        logger.info("  Varied:      %s", ", ".join(varied_keys))
    logger.info("%s", "=" * 60)

    names = []
    for c in combos:
        name = _make_experiment_name(base_name, c.get("_flat", {}), varied_keys)
        names.append(name)
        logger.info("  %s", name)

    if bc_warmstart_dir is not None:
        _validate_bc_warmstart_combos(bc_warmstart_dir, combos, names)
        logger.info("BC warm-start directory: %s", bc_warmstart_dir)
    # Every combo before any is written: --distribute sets all folders up in one go.
    for combo, name in zip(combos, names):
        _check_combo_obs_record(adapter, name, combo["training_params"], track_override, re_initialize)
    if not re_initialize:
        # With a BC warm start too: a folder with progress of its own is resumed.
        for combo, name in zip(combos, names):
            _check_combo_io_encoding(adapter, name, combo["training_params"], track_override)
            _check_combo_qtable(adapter, name, combo["training_params"], track_override)

    if distribute:
        all_runs = _run_distributed(
            adapter,
            combos,
            names,
            track_override,
            no_interrupt=no_interrupt,
            re_initialize=re_initialize,
            bc_warmstart_dir=bc_warmstart_dir,
            **distribute_kwargs,
        )
    else:
        all_runs = _run_local(
            adapter,
            combos,
            names,
            track_override=track_override,
            no_interrupt=no_interrupt,
            re_initialize=re_initialize,
            bc_warmstart_dir=bc_warmstart_dir,
        )

    # Final summary table
    logger.info("=== Grid search complete — %d run(s) ===", n)
    logger.info("  %-50s  %12s", "Experiment", "Best Reward")
    for exp_name, exp_data in sorted(
        all_runs,
        key=lambda x: -max((s.reward for s in x[1].greedy_sims), default=float("-inf")),
    ):
        best = max((s.reward for s in exp_data.greedy_sims), default=float("-inf"))
        logger.info("  %-50s  %+12.1f", exp_name, best)

    # Cross-experiment summary report
    summary_root = adapter.experiment_dir_root(training_spec, track_override)
    summary_dir = f"{summary_root}/{base_name}__summary"
    try:
        _analytics_mod = __import__(f"games.{game_name}.analytics", fromlist=["save_grid_summary"])
        _analytics_mod.save_grid_summary(all_runs, varied_keys, summary_dir, base_name)
    except (ImportError, AttributeError):
        logger.debug(
            "Game-specific save_grid_summary not available for %s; using framework fallback.",
            game_name,
        )
        from framework.analytics import save_grid_summary

        save_grid_summary(all_runs, varied_keys, summary_dir, base_name)
    logger.info("Summary report: %s/summary.md", summary_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search over training/reward params (multi-game)")
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to grid search YAML config (not needed with --consolidate)",
    )
    parser.add_argument(
        "--game",
        default=None,
        choices=sorted(GAME_ADAPTERS.keys()),
        help="Override game (default: from YAML 'game:' field, or tmnf)",
    )
    parser.add_argument(
        "--track",
        default=None,
        help="Override the track / map name from the config.",
    )
    parser.add_argument(
        "--no-interrupt",
        action="store_true",
        help="Skip all 'Press Enter' prompts (run fully automated)",
    )
    parser.add_argument(
        "--re-initialize",
        action="store_true",
        help="Start each run from fresh random small-positive weights, "
        "ignoring any existing weights file. Skips probe and cold-start.",
    )
    parser.add_argument(
        "--live-gui",
        action="store_true",
        help=(
            "Show a live GUI window with per-step reward components (rolling avg "
            "of 5 steps) and observation values while each run trains."
        ),
    )
    parser.add_argument(
        "--distribute",
        action="store_true",
        help="Act as coordinator: serve work items over HTTP and wait for "
        "workers to post results instead of running locally",
    )
    parser.add_argument(
        "--consolidate",
        nargs="+",
        metavar="DIR",
        help="Consolidate previous grid-search experiment folders into one "
        "summary. Each DIR is a path to an experiment directory containing "
        "results/experiment_data.json. Example: "
        "python grid_search.py --consolidate "
        "experiments/tmnf/genetic/a03_centerline/gs/ms0.05 "
        "experiments/tmnf/genetic/a03_centerline/gs/ms0.1 "
        "--summary-name my_summary",
    )
    parser.add_argument(
        "--summary-name",
        default="consolidated",
        help="Base name for the consolidated summary (default: 'consolidated'). Used with --consolidate.",
    )
    parser.add_argument(
        "--summary-dir",
        default=None,
        help="Output directory for the consolidated summary report. "
        "If not given, inferred from experiment paths. Used with --consolidate.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Coordinator HTTP port when --distribute is set (default: 5555, or value from config distribute.port)",
    )
    parser.add_argument(
        "--bind-host",
        default=None,
        help="Coordinator bind host/IP when --distribute is set "
        "(default: 0.0.0.0, or value from config distribute.bind_host).",
    )
    parser.add_argument(
        "--token",
        default=None,
        metavar="SECRET",
        help="Shared secret for worker authentication; falls back to "
        "TMNF_GRID_TOKEN env var (auto-generated UUID if neither provided)",
    )
    parser.add_argument(
        "--heartbeat-timeout",
        type=float,
        default=None,
        help="Seconds before a silent worker's item is re-queued "
        "(default: 60, or value from config distribute.heartbeat_timeout)",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Times a combo may be dispatched (failure or heartbeat timeout) before it is "
        "recorded as failed and the grid finishes without it "
        "(default: 3, or value from config distribute.max_attempts)",
    )
    parser.add_argument(
        "--refusal-timeout",
        type=float,
        default=None,
        metavar="S",
        help="Seconds to wait for another worker after one refused the grid for missing BC warm-start "
        "files (default: 600, or value from config distribute.refusal_timeout)",
    )
    parser.add_argument(
        "--worker-idle-timeout",
        type=float,
        default=None,
        metavar="S",
        help="Give up when no worker has been connected for this long and nothing is running "
        "(default: 0 = wait, or value from config distribute.worker_idle_timeout; "
        "when every local worker has exited it gives up after 30 s unless this is set)",
    )
    parser.add_argument(
        "--local-workers",
        type=int,
        default=None,
        help="Spawn N local distributed.worker subprocesses automatically. "
        "Useful for running multiple SC2 instances on one machine "
        "(default: 1, or value from config distribute.local_workers).",
    )
    parser.add_argument(
        "--allow-non-lan",
        action="store_true",
        help="Allow non-LAN/public worker source IPs. By default the "
        "coordinator only accepts loopback/private/link-local clients.",
    )
    parser.add_argument(
        "--monitor-username",
        default=None,
        help="Username for the mobile run monitor (default: 'monitor', or "
        "value from config distribute.monitor_username).",
    )
    parser.add_argument(
        "--monitor-password",
        default=None,
        help="Password for the mobile run monitor (default: shared worker "
        "token, or value from config distribute.monitor_password).",
    )
    parser.add_argument(
        "--local-worker-stagger",
        type=float,
        default=None,
        metavar="S",
        help="Seconds to wait between launching consecutive local workers "
        "(default: 5.0, or value from config distribute.local_worker_stagger). "
        "Prevents parallel SC2 binaries from racing on the same .SC2Map file "
        "(issue #254). Set to 0 to disable.",
    )
    parser.add_argument(
        "--bc-warmstart-dir",
        default=None,
        metavar="DIR",
        help=(
            "Path to an existing BC-trained experiment directory containing "
            "policy_weights.yaml and bc_summary.json.  Every grid combo will be "
            "warm-started from those weights.  A policy-compatibility check is "
            "performed before any training starts.  Mutually exclusive with an "
            "inline 'bc:' section in the grid config YAML."
        ),
    )
    parser.add_argument(
        "--log-stats-every",
        type=int,
        default=None,
        metavar="N",
        dest="log_stats_every",
        help=(
            "Override training_params log_stats_every_n_sims for every combo — "
            "print an action and reward breakdown every N episodes/generations.  "
            "1 = every episode.  0 = disable.  Fires on every Nth episode "
            "regardless of whether a new best was found.  Overrides any value set "
            "in the grid config YAML."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help=(
            "Write logs to PATH in addition to the terminal.  The file always "
            "captures full DEBUG output regardless of --log-level, while the "
            "terminal verbosity stays governed by --log-level.  The file is "
            "opened fresh on each run (overwrites).  At DEBUG the file also "
            "captures SC2 state snapshots (available actions, units, buildings) "
            "every ~10 s."
        ),
    )
    args = parser.parse_args()

    _log_level = getattr(logging, args.log_level)
    _log_fmt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    _log_datefmt = "%H:%M:%S"
    # The terminal verbosity is controlled by --log-level; the file always
    # captures DEBUG.  The root logger must therefore sit at the most verbose
    # of the two (DEBUG when a file is requested) so records can reach the file
    # handler, while the console handler is filtered to --log-level on its own.
    _root_level = min(_log_level, logging.DEBUG) if args.log_file else _log_level
    logging.basicConfig(level=_root_level, format=_log_fmt, datefmt=_log_datefmt)
    if args.log_file:
        # Keep the terminal at --log-level even though the root is now DEBUG.
        for _h in logging.getLogger().handlers:
            _h.setLevel(_log_level)
        _fh = logging.FileHandler(args.log_file, mode="w", encoding="utf-8", delay=False)
        _fh.setLevel(logging.DEBUG)
        _fh.setFormatter(logging.Formatter(_log_fmt, datefmt=_log_datefmt))
        logging.getLogger().addHandler(_fh)
        logger.info("Logging to file: %s (DEBUG level)", args.log_file)

    logger.info("gamer-ai code version: %s", code_version())

    if args.consolidate:
        _consolidate(args.consolidate, args.summary_name, args.summary_dir)
        return

    if args.config is None:
        parser.error("config is required when not using --consolidate")

    if args.local_workers is not None:
        try:
            args.local_workers = _parse_non_negative_int(args.local_workers, "--local-workers")
        except ValueError as exc:
            parser.error(str(exc))
    if args.local_workers not in (None, 0) and not args.distribute:
        parser.error("--local-workers requires --distribute")

    (
        base_name,
        game_name,
        track_override,
        training_spec,
        reward_spec,
        distribute_cfg,
        bc_cfg,
    ) = _load_grid_config(args.config)

    # CLI --game / --track override YAML values
    game_name = getattr(args, "game", None) or game_name
    track_override = getattr(args, "track", None) or track_override

    if args.log_stats_every is not None:
        try:
            args.log_stats_every = _parse_non_negative_int(args.log_stats_every, "--log-stats-every")
        except ValueError as exc:
            parser.error(str(exc))

    adapter = GAME_ADAPTERS[game_name]()

    # Multi-map support: detect if a map-axis key is a list in the training spec.
    try:
        map_axis_key, map_values = _extract_map_axis(training_spec)
    except ValueError as exc:
        parser.error(str(exc))
    if map_axis_key is not None and track_override is not None:
        parser.error(
            f"Multi-map mode (training_params.{map_axis_key} is a list) is mutually exclusive "
            "with a fixed track override from --track or the config 'track:' key; "
            "the override would force every map to run against the same track. "
            "Remove one of them."
        )
    if map_axis_key is not None:
        logger.info(
            "Multi-map mode: %d map(s) — %s = %s",
            len(map_values),
            map_axis_key,
            map_values,
        )
    if args.log_stats_every is not None:
        logger.info(
            "Overriding training_params log_stats_every_n_sims = %d from --log-stats-every",
            args.log_stats_every,
        )

    # ------------------------------------------------------------------
    # BC warm-start: resolve warmstart dir once (before any map loop).
    # ------------------------------------------------------------------
    map_specs = [{**training_spec, map_axis_key: v} for v in map_values] if map_axis_key else [training_spec]
    bc_warmstart_dir: str | None = None
    if args.bc_warmstart_dir and bc_cfg:
        logger.warning(
            "--bc-warmstart-dir and an inline 'bc:' section are both present; "
            "--bc-warmstart-dir takes precedence and the 'bc:' section will be ignored."
        )
    if args.bc_warmstart_dir:
        bc_warmstart_dir = args.bc_warmstart_dir
    elif bc_cfg:
        # For multi-map inline BC, use the first map value's training spec.
        bc_spec = dict(training_spec)
        if map_axis_key is not None:
            bc_spec[map_axis_key] = map_values[0]
        bc_warmstart_dir = _run_inline_bc(
            bc_cfg, adapter, base_name, bc_spec, track_override, game_name, map_specs=map_specs
        )
    if bc_warmstart_dir is not None and args.re_initialize:
        combos = _map_combos(base_name, map_specs, reward_spec)
        _check_bc_own_folder(bc_warmstart_dir, adapter, combos, track_override)
    # Every combo of every map, before any folder is written.
    # --re-initialize too: a combo that starts over starts from the BC weights again.
    if bc_warmstart_dir is not None:
        _check_bc_qtable(bc_warmstart_dir, adapter, _map_combos(base_name, map_specs), track_override)
        _check_bc_clone_observations(bc_warmstart_dir, _map_combos(base_name, map_specs), track_override)

    # ------------------------------------------------------------------
    # Distributed mode: resolve all kwargs once before any map loop.
    # ------------------------------------------------------------------
    distribute_kwargs: dict[str, Any] = {}
    if args.distribute:
        if args.local_workers is not None:
            local_workers = args.local_workers
        else:
            try:
                local_workers = _parse_non_negative_int(
                    distribute_cfg.get("local_workers", 1),
                    "distribute.local_workers",
                )
            except ValueError as exc:
                parser.error(str(exc))
        port = args.port or distribute_cfg.get("port", 5555)
        bind_host = args.bind_host or distribute_cfg.get("bind_host", "0.0.0.0")
        cfg_allow_non_lan = bool(distribute_cfg.get("allow_non_lan", False))
        allow_non_lan = args.allow_non_lan or cfg_allow_non_lan
        hb_timeout = args.heartbeat_timeout or distribute_cfg.get("heartbeat_timeout", 60.0)
        if args.local_worker_stagger is not None:
            local_worker_stagger = args.local_worker_stagger
        else:
            raw_stagger = distribute_cfg.get("local_worker_stagger", 5.0)
            try:
                local_worker_stagger = float(raw_stagger)
            except (TypeError, ValueError):
                parser.error(f"distribute.local_worker_stagger must be a non-negative number, got {raw_stagger!r}")
        if local_worker_stagger < 0:
            parser.error("--local-worker-stagger must be >= 0")
        raw_attempts = args.max_attempts if args.max_attempts is not None else distribute_cfg.get("max_attempts", 3)
        try:
            max_attempts = int(raw_attempts)
        except (TypeError, ValueError):
            parser.error(f"distribute.max_attempts must be an integer >= 1, got {raw_attempts!r}")
        if max_attempts < 1:
            parser.error("--max-attempts must be >= 1")
        timeouts: dict[str, float] = {}
        for key, flag, default in (
            ("refusal_timeout", args.refusal_timeout, 600.0),
            ("worker_idle_timeout", args.worker_idle_timeout, 0.0),
        ):
            raw = flag if flag is not None else distribute_cfg.get(key, default)
            try:
                timeouts[key] = float(raw)
            except (TypeError, ValueError):
                parser.error(f"distribute.{key} must be a number of seconds, got {raw!r}")
        if not timeouts["refusal_timeout"] > 0:
            parser.error("--refusal-timeout must be > 0")
        if not timeouts["worker_idle_timeout"] >= 0:
            parser.error("--worker-idle-timeout must be >= 0")
        token = args.token or os.environ.get("TMNF_GRID_TOKEN") or str(_uuid.uuid4())
        if not (args.token or os.environ.get("TMNF_GRID_TOKEN")):
            token_preview = f"{token[:8]}..." if len(token) > 8 else "[redacted]"
            logger.info(
                "Auto-generated token for distributed run (%s). Pass it to workers via --token or TMNF_GRID_TOKEN.",
                token_preview,
            )
        monitor_username = args.monitor_username or distribute_cfg.get("monitor_username") or "monitor"
        monitor_password = args.monitor_password or distribute_cfg.get("monitor_password") or token
        distribute_kwargs = dict(
            token=token,
            port=port,
            heartbeat_timeout=hb_timeout,
            max_attempts=max_attempts,
            refusal_timeout=timeouts["refusal_timeout"],
            worker_idle_timeout=timeouts["worker_idle_timeout"] or None,
            bind_host=bind_host,
            allow_non_lan=allow_non_lan,
            game_name=game_name,
            monitor_username=monitor_username,
            monitor_password=monitor_password,
            local_workers=local_workers,
            local_worker_start_stagger_s=local_worker_stagger,
        )
        logger.info("  Distribute config:")
        for k, v in distribute_cfg.items():
            logger.info("    %s: %s", k, v)

    # ------------------------------------------------------------------
    # Run: per-map loop or single pass.
    # ------------------------------------------------------------------
    if map_axis_key is not None:
        for map_val in map_values:
            logger.info("=== Map: %s ===", map_val)
            map_training_spec = dict(training_spec)
            map_training_spec[map_axis_key] = map_val
            _run_map_grid(
                adapter,
                base_name,
                game_name,
                map_training_spec,
                reward_spec,
                track_override,
                no_interrupt=args.no_interrupt,
                re_initialize=args.re_initialize,
                live_gui=args.live_gui,
                log_stats_every=args.log_stats_every,
                bc_warmstart_dir=bc_warmstart_dir,
                distribute=args.distribute,
                distribute_kwargs=distribute_kwargs,
            )
    else:
        _run_map_grid(
            adapter,
            base_name,
            game_name,
            training_spec,
            reward_spec,
            track_override,
            no_interrupt=args.no_interrupt,
            re_initialize=args.re_initialize,
            live_gui=args.live_gui,
            log_stats_every=args.log_stats_every,
            bc_warmstart_dir=bc_warmstart_dir,
            distribute=args.distribute,
            distribute_kwargs=distribute_kwargs,
        )


if __name__ == "__main__":
    main()
