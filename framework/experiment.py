"""Which folder an experiment lives in, and what its ``training_params.yaml`` says.

Shared by every entry point that opens an experiment (``main.py`` and its modes,
the per-game ``--eval`` / ``--play``, ``scripts/long_run.py`` and
``scripts/run_supervised.py``) and by ``grid_search.py``, so that one folder
means the same to all of them.

**Promoted keys.** A policy setting may sit at the top level of
``training_params`` (that is how grid search sweeps it).  The policy reads
``policy_params`` only, so a saved experiment holds such a value in both
places: :func:`saved_training_params` writes it, :func:`load_training_params`
fills it in for folders written before that.

**Lookup.** :func:`find_experiment` takes a name or a directory.  A name is
searched for under every policy type and track of the game.
"""

from __future__ import annotations

import glob
import importlib
import logging
import os
from dataclasses import dataclass
from typing import Any

import yaml

from framework.policies import POLICY_REGISTRY, BasePolicy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Top-level training_params keys that are policy settings
# ---------------------------------------------------------------------------

# Top-level training_params keys that should be forwarded into policy_params.
# Allows grid axes like `epsilon: [0.5, 1.0]` without nesting inside policy_params.
# mcts_c is renamed to c because that's what MCTSPolicy.from_cfg expects.
POLICY_PARAM_MAP = {
    "hidden_sizes": "hidden_sizes",  # neural_net / reinforce / neural_dqn
    "hidden_size": "hidden_size",  # lstm
    "learning_rate": "learning_rate",  # reinforce / neural_dqn
    "entropy_coeff": "entropy_coeff",  # reinforce
    "baseline": "baseline",  # reinforce
    "batch_size": "batch_size",  # neural_dqn
    "target_update_freq": "target_update_freq",  # neural_dqn
    "epsilon_decay_steps": "epsilon_decay_steps",  # neural_dqn
    "double_dqn": "double_dqn",  # neural_dqn (v0.3.1)
    "dueling": "dueling",  # neural_dqn (v0.3.1)
    "huber_loss": "huber_loss",  # neural_dqn (v0.3.1)
    "huber_kappa": "huber_kappa",  # neural_dqn (v0.3.1)
    "max_grad_norm": "max_grad_norm",  # neural_dqn (v0.3.1)
    "epsilon": "epsilon",  # epsilon_greedy
    "epsilon_decay": "epsilon_decay",  # epsilon_greedy
    "epsilon_min": "epsilon_min",  # epsilon_greedy
    "alpha": "alpha",  # epsilon_greedy / mcts
    "gamma": "gamma",  # epsilon_greedy / mcts / neural_dqn / reinforce
    "n_bins": "n_bins",  # epsilon_greedy / mcts
    "mcts_c": "c",  # mcts (renamed)
    "population_size": "population_size",  # genetic / cmaes / lstm
    "elite_k": "elite_k",  # genetic
    "mutation_scale": "mutation_scale",  # genetic (sc2_genetic / genetic)
    "mutation_share": "mutation_share",  # genetic (sc2_genetic / genetic)
    "initial_sigma": "initial_sigma",  # cmaes
    "covariance": "covariance",  # cmaes
    "eval_episodes": "eval_episodes",  # genetic / cmaes
}

# Guard against silent regressions when adding or editing promoted top-level
# training_params keys. If one of these entries is removed or renamed
# incorrectly, grid configs can silently fall back to policy defaults.
EXPECTED_POLICY_PARAM_MAP = {
    "hidden_sizes": "hidden_sizes",
    "hidden_size": "hidden_size",
    "learning_rate": "learning_rate",
    "entropy_coeff": "entropy_coeff",
    "baseline": "baseline",
    "batch_size": "batch_size",
    "target_update_freq": "target_update_freq",
    "epsilon_decay_steps": "epsilon_decay_steps",
    "epsilon": "epsilon",
    "epsilon_decay": "epsilon_decay",
    "epsilon_min": "epsilon_min",
    "alpha": "alpha",
    "gamma": "gamma",
    "n_bins": "n_bins",
    "mcts_c": "c",
    "population_size": "population_size",
    "elite_k": "elite_k",
    "mutation_scale": "mutation_scale",
    "mutation_share": "mutation_share",
    "initial_sigma": "initial_sigma",
    "covariance": "covariance",
    "eval_episodes": "eval_episodes",
    "double_dqn": "double_dqn",
    "dueling": "dueling",
    "huber_loss": "huber_loss",
    "huber_kappa": "huber_kappa",
    "max_grad_norm": "max_grad_norm",
}


def _validate_policy_param_map() -> None:
    """Fail fast if promoted training_params keys are miswired.

    This provides a lightweight regression check in environments where the
    pure-logic promotion path is imported without the full training stack.
    """
    mismatches = {
        src: (expected_dst, POLICY_PARAM_MAP.get(src))
        for src, expected_dst in EXPECTED_POLICY_PARAM_MAP.items()
        if POLICY_PARAM_MAP.get(src) != expected_dst
    }
    if mismatches:
        details = ", ".join(
            f"{src}->{actual!r} (expected {expected!r})" for src, (expected, actual) in sorted(mismatches.items())
        )
        raise RuntimeError(f"Invalid _POLICY_PARAM_MAP entries: {details}")


_validate_policy_param_map()


def _policy_class(policy_type: str) -> type[BasePolicy] | None:
    if policy_type.startswith("sc2_"):
        # Callers run before the SC2 adapter has registered its policies.
        importlib.import_module("games.sc2.sc2_policies")
        importlib.import_module("games.sc2.cnn_policy")
    return POLICY_REGISTRY.get(policy_type)


def _only_the_training_loop_reads(policy_type: str, key: str) -> bool:
    """True if *key* must stay out of *policy_type*'s policy_params.

    That is ``mutation_scale`` for a hill-climbing policy without such a
    parameter: the loop takes it from RunConfig.  Any other key that a policy
    does not take is read by nothing, so it stays in and the policy refuses it.
    """
    if key != "mutation_scale":
        return False
    cls = _policy_class(policy_type)
    if cls is None or cls.LOOP_TYPE != "hill_climbing":
        return False
    # hill_climbing itself declares no parameters and accepts any key.
    return bool(cls.VALID_POLICY_PARAMS) and key not in cls.VALID_POLICY_PARAMS


def build_policy_params(t: dict[str, Any]) -> dict[str, Any]:
    """
    Build the policy_params dict for train_rl from a training combo.

    Policy-specific hyperparams can be specified in two ways in a grid config:
      1. Nested:   policy_params: {epsilon: 0.5}  (passes through as-is)
      2. Top-level: epsilon: 0.5                  (promoted via POLICY_PARAM_MAP)

    Top-level keys take precedence so that grid search axes like
    `epsilon: [0.5, 1.0]` work without nesting inside policy_params.

    A top-level ``mutation_scale`` is not promoted to a hill-climbing policy
    without that parameter. Nested keys are passed through, and validated by
    the policy.
    """
    params = dict(t.get("policy_params") or {})
    policy_type = t.get("policy_type", "hill_climbing")
    for tkey, pkey in POLICY_PARAM_MAP.items():
        if tkey in t and not _only_the_training_loop_reads(policy_type, pkey):
            params[pkey] = t[tkey]
    return params


def _with_promoted_params(t: dict[str, Any], *, top_level_wins: bool) -> dict[str, Any]:
    """*t* with its top-level policy settings also under ``policy_params``.

    Only settings the policy takes are copied: ``mutation_scale`` and
    ``mutation_share`` are also read by the training loop, and stay top-level
    only for a policy without them.  Returns *t* itself if nothing changes.
    """
    top = [(tkey, pkey) for tkey, pkey in POLICY_PARAM_MAP.items() if tkey in t]
    if not top:
        return t
    cls = _policy_class(t.get("policy_type", "hill_climbing"))
    takes = cls.VALID_POLICY_PARAMS if cls is not None else frozenset()
    nested = dict(t.get("policy_params") or {})
    merged = dict(nested)
    for tkey, pkey in top:
        if pkey in takes and (top_level_wins or pkey not in merged):
            merged[pkey] = t[tkey]
    if merged == nested:
        return t
    return {**t, "policy_params": merged}


def saved_training_params(t: dict[str, Any]) -> dict[str, Any]:
    """A grid combo *t* as written to an experiment's ``training_params.yaml``.

    The top-level keys stay (the training loop, reports and summaries read
    them); ``policy_params`` gets the same value, which is the one trained.
    """
    return _with_promoted_params(t, top_level_wins=True)


def load_training_params(path: str) -> dict[str, Any]:
    """An experiment's ``training_params.yaml``, ready for a ``policy_params`` reader.

    ``policy_params`` wins over a top-level key of the same setting; a setting
    found at the top level only (a grid folder written by an earlier version) is
    filled in.  The file is not changed.
    """
    with open(path) as f:
        t = yaml.safe_load(f) or {}
    loaded = _with_promoted_params(t, top_level_wins=False)
    nested = t.get("policy_params") or {}
    effective = loaded.get("policy_params") or {}
    added = sorted(k for k in effective if k not in nested)
    if added:
        logger.info("%s: policy settings taken from the top level: %s", path, ", ".join(added))
    for tkey, pkey in POLICY_PARAM_MAP.items():
        if tkey in t and pkey in nested and nested[pkey] != t[tkey]:
            logger.info(
                "%s: the policy gets policy_params.%s=%r, not the top-level %s=%r",
                path,
                pkey,
                nested[pkey],
                tkey,
                t[tkey],
            )
    return loaded


# ---------------------------------------------------------------------------
# Finding an experiment
# ---------------------------------------------------------------------------


class ExperimentLookupError(ValueError):
    """No single experiment folder can be chosen; the message says why."""


@dataclass(frozen=True)
class Experiment:
    """Where an experiment is (or will be created)."""

    path: str
    name: str
    #: Track/map override to use: ``--track``, else the one the folder was made with
    #: when its ``training_params.yaml`` does not say (``main.py --track`` is not saved).
    track: str | None
    exists: bool


def _is_experiment(path: str) -> bool:
    return any(os.path.isfile(os.path.join(path, f)) for f in ("training_params.yaml", "policy_weights.yaml"))


def _runs_in(path: str) -> list[str]:
    """The experiment folders directly inside *path* (a grid search's combinations)."""
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(glob.escape(path), "*", "training_params.yaml")))


def _master_params(adapter: Any, base: str) -> dict[str, Any]:
    with open(os.path.join(base, adapter.config_dir, "training_params.yaml")) as f:
        return yaml.safe_load(f)


def _game_root(adapter: Any, master: dict) -> str:
    """``experiments/<game>``, as the adapter lays folders out."""
    return os.path.dirname(os.path.dirname(adapter.experiment_dir_root(master, None)))


def _folder_track(adapter: Any, path: str, track: str | None, base: str) -> str | None:
    """The track override that a run of the existing folder *path* needs.

    ``--track`` if given.  Else the folder's track, when it is neither what the
    folder's config says nor the master config's: a folder under the master's
    track whose config names another one was edited on purpose.
    """
    params_file = os.path.join(path, "training_params.yaml")
    if track or not os.path.isfile(params_file):
        return track
    with open(params_file) as f:
        params = yaml.safe_load(f) or {}
    parts = os.path.abspath(path).split(os.sep)
    game = os.path.basename(_game_root(adapter, params))
    # .../experiments/<game>/<policy_type>/<track>/<name...>
    for i in range(len(parts) - 5, -1, -1):
        if parts[i] == "experiments" and parts[i + 1] == game:
            folder_track = parts[i + 3]
            break
    else:
        return None
    labels = (os.path.basename(adapter.experiment_dir_root(t, None)) for t in (params, _master_params(adapter, base)))
    if folder_track in labels:
        return None
    if folder_track.startswith("ALE_"):  # Atari's ids have a "/", which a folder name cannot
        folder_track = folder_track.replace("_", "/", 1)
    logger.info("%s was made for track/map %s; using it", path, folder_track)
    return folder_track


def _listing(paths: list[str]) -> str:
    return "".join(f"\n  {p}" for p in paths)


def is_directory_argument(experiment: str) -> bool:
    """True if *experiment* can only be meant as a path, never as a name."""
    return os.path.isabs(experiment) or experiment.replace(os.sep, "/").split("/")[0] in (".", "..", "experiments")


def find_experiment(
    adapter: Any, experiment: str, track: str | None, *, must_exist: bool = False, base: str = ""
) -> Experiment:
    """Resolve *experiment*, a name or the path of an experiment directory.

    A name is looked up under every policy type and track of the game (only
    under *track* when given).  One match is used; several are refused and
    listed.  Without a match the run is new, in the folder the master config
    gives; ``must_exist`` (evaluation and the like) refuses instead.
    *base* is the directory that holds ``experiments/``, default the current one.
    """
    for path in (experiment, os.path.join(base, experiment)):
        if os.path.isfile(os.path.join(path, "training_params.yaml")):
            path = os.path.normpath(path)
            return Experiment(path, os.path.basename(path), _folder_track(adapter, path, track, base), True)
        if os.path.isdir(path) and (os.path.isabs(experiment) or os.sep in experiment):
            runs = _runs_in(path)
            if runs:
                raise ExperimentLookupError(
                    f"{experiment} is a grid-search folder holding several runs; pass one of:{_listing(runs)}"
                )
    if is_directory_argument(experiment):
        raise ExperimentLookupError(f"No experiment directory at {experiment} (it has no training_params.yaml).")

    master = _master_params(adapter, base)
    default = os.path.join(base, adapter.experiment_dir(experiment, master, track))
    root = os.path.join(base, _game_root(adapter, master))
    pattern = os.path.join(glob.escape(root), "*", "*", glob.escape(experiment))

    by_real_path: dict[str, str] = {}
    groups: list[str] = []
    for path in [default, *sorted(glob.glob(pattern))]:
        if _is_experiment(path):
            by_real_path.setdefault(os.path.realpath(path), os.path.normpath(path))
        elif _runs_in(path):
            groups.append(os.path.normpath(path))
    found = list(by_real_path.values())
    groups = sorted(set(groups))

    elsewhere: list[str] = []
    if track:
        label = os.path.basename(adapter.experiment_dir_root(master, track))
        depth = len(os.path.normpath(experiment).split(os.sep))

        def _on_track(path: str) -> bool:
            return path.split(os.sep)[-depth - 1] == label

        elsewhere = [p for p in found + groups if not _on_track(p)]
        found = [p for p in found if _on_track(p)]
        groups = [p for p in groups if _on_track(p)]

    if len(found) + len(groups) > 1:
        candidates = found + [run for group in groups for run in _runs_in(group)]
        raise ExperimentLookupError(
            f"Several experiments are named {experiment!r}; pass the directory of the one you mean:"
            f"{_listing(candidates)}"
        )
    if groups:
        raise ExperimentLookupError(
            f"{groups[0]} is a grid-search folder holding several runs; pass one of:{_listing(_runs_in(groups[0]))}"
        )
    if found:
        logger.info("Using the existing experiment %s", found[0])
        return Experiment(found[0], experiment, _folder_track(adapter, found[0], track, base), True)

    if elsewhere:
        master_policy = os.path.basename(os.path.dirname(adapter.experiment_dir_root(master, track)))
        depth = len(os.path.normpath(experiment).split(os.sep))
        other_policy = [p for p in elsewhere if p.split(os.sep)[-depth - 2] != master_policy]
        if other_policy or must_exist:
            raise ExperimentLookupError(
                f"No experiment {experiment!r} on track/map {track}, but there is one elsewhere. Drop --track, "
                f"pass its directory, or use another name:{_listing(elsewhere)}"
            )
        logger.info("New run on %s; runs of the same name elsewhere:%s", track, _listing(elsewhere))
    if must_exist and not os.path.isdir(default):
        raise ExperimentLookupError(f"Experiment directory not found: no experiment named {experiment!r} under {root}.")
    return Experiment(os.path.normpath(default), experiment, track, os.path.isdir(default))
