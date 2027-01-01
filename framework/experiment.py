"""Which folder an experiment lives in, and what its ``training_params.yaml`` says.

Shared by every entry point that opens an experiment (``main.py`` and its modes,
the per-game ``--eval`` / ``--play``, ``scripts/long_run.py`` and
``scripts/run_supervised.py``) and by ``grid_search.py``, so that one folder
means the same to all of them.

**Promoted keys.** A policy setting may sit at the top level of
``training_params`` (that is how grid search sweeps it).  The policy reads
``policy_params`` only.  :func:`saved_training_params` and
:func:`new_training_params` write a file that says what the policy gets
(``settings_format: 2``); for a folder written before that,
:func:`load_training_params` establishes it from a record and refuses if
nothing does.  It never guesses.

**Lookup.** :func:`find_experiment` takes a name or a directory.  A name is
searched for under every policy type and track of the game.
"""

from __future__ import annotations

import copy
import glob
import gzip
import importlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any

import yaml

from framework.game_adapter import GAME_ADAPTERS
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


#: In a saved ``training_params.yaml``: ``policy_params`` holds every top-level
#: setting the policy gets, and nothing else is read from the top level.
SETTINGS_KEY = "settings_format"
SETTINGS_FORMAT = 2


class ExperimentLookupError(ValueError):
    """No single experiment folder can be chosen or read; the message says why."""


class SettingsError(ExperimentLookupError):
    """Nothing says what the policy in a folder was trained with."""


def _top_level_settings(t: dict[str, Any]) -> list[tuple[str, str]]:
    """``(top-level key, policy_params key)`` of the settings in *t* that its policy takes.

    ``mutation_scale`` and ``mutation_share`` are also read by the training
    loop, and are no policy setting of a policy without them.
    """
    top = [(tkey, pkey) for tkey, pkey in POLICY_PARAM_MAP.items() if tkey in t]
    if not top:
        return []
    cls = _policy_class(t.get("policy_type", "hill_climbing"))
    takes = cls.VALID_POLICY_PARAMS if cls is not None else frozenset()
    return [(tkey, pkey) for tkey, pkey in top if pkey in takes]


def saved_training_params(t: dict[str, Any]) -> dict[str, Any]:
    """A grid combo *t* as written to an experiment's ``training_params.yaml``.

    The top-level keys stay (the training loop, reports and summaries read
    them); ``policy_params`` gets the same value, which is the one trained, and
    the file is marked.  Returns *t* itself if its policy takes no top-level key.
    """
    top = _top_level_settings(t)
    if not top:
        return t
    # Copies: yaml.dump would write a list held twice as an anchor and an alias to it.
    params = {**(t.get("policy_params") or {}), **{pkey: copy.deepcopy(t[tkey]) for tkey, pkey in top}}
    return {**t, "policy_params": params, SETTINGS_KEY: SETTINGS_FORMAT}


def new_training_params(master_file: str, path: str) -> None:
    """Start a new ``main.py`` experiment's ``training_params.yaml`` from the master config.

    A copy, marked if the master has a top-level key its policy takes:
    ``main.py`` does not pass those on.
    """
    shutil.copy(master_file, path)
    with open(path) as f:
        t = yaml.safe_load(f) or {}
    if _top_level_settings(t) and SETTINGS_KEY not in t:
        with open(path, "a") as f:
            f.write(f"\n# The policy reads policy_params only.\n{SETTINGS_KEY}: {SETTINGS_FORMAT}\n")


def _recorded_params(folder: str, policy_type: str) -> tuple[str, dict[str, Any]] | None:
    """``(file, training_params)`` as a finished run of *folder* was given them, or None.

    ``experiment_data.json`` is written when a ``grid_search.py`` run returns;
    the chunk files by each ``scripts/long_run.py`` chunk.  ``main.py`` alone
    writes neither, and an interrupted first run leaves none.
    """
    chunks = sorted(glob.glob(os.path.join(glob.escape(folder), "chunks", "chunk_*.json.gz")))
    candidates = [os.path.join(folder, "results", name) for name in ("experiment_data.json", "chunk_data.json")]
    for path in candidates + chunks[-1:]:
        if not os.path.isfile(path):
            continue
        opener = gzip.open if path.endswith(".gz") else open
        try:
            with opener(path, "rt", encoding="utf-8") as f:
                params = json.load(f)["training_params"]
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Cannot read %s: %s", path, exc)
            continue
        if isinstance(params, dict) and params.get("policy_type", "hill_climbing") == policy_type:
            return path, params
    return None


def _comments(text: str) -> set[str]:
    found = (re.search(r"(?:^|\s)#\s*(.*\S)", line) for line in text.splitlines())
    return {m.group(1) for m in found if m and len(m.group(1)) >= 8}


def _is_master_copy(text: str, master_file: str) -> bool:
    """True if *text* holds comment lines of the master config: ``main.py`` copied it.

    ``grid_search.py`` writes ``yaml.dump`` output, which has no comments.  A
    file without them proves nothing either way.
    """
    with open(master_file) as f:
        return len(_comments(text) & _comments(f.read())) >= 2


#: What ``main.py`` gives a policy for a setting absent from ``policy_params``,
#: for the only keys a master config has ever had at the top level.  Any other
#: absent setting is taken to differ from a top-level value.
_SC2_MUTATION_DEFAULTS = {"mutation_scale": 0.1, "mutation_share": 0.3}


def _main_reading(t: dict[str, Any], pkey: str) -> tuple[bool, Any]:
    """``(known, value)`` the policy gets for *pkey* if only ``policy_params`` is passed."""
    nested = t.get("policy_params") or {}
    if pkey in nested:
        return True, nested[pkey]
    policy_type = t.get("policy_type", "hill_climbing")
    if policy_type == "genetic":
        # train_rl hands the loop's mutation_scale on as the policy's fallback.
        defaults = {"mutation_scale": t.get("mutation_scale", 0.05), "mutation_share": 1.0}
    elif policy_type in ("sc2_genetic", "sc2_hierarchical"):
        defaults = _SC2_MUTATION_DEFAULTS
    else:
        defaults = {}
    return pkey in defaults, defaults.get(pkey)


def _refusal(path: str, t: dict[str, Any], top: list[tuple[str, str]], lines: list[str]) -> SettingsError:
    nested = t.get("policy_params") or {}
    block = yaml.safe_dump(
        {"policy_params": {**nested, **{pkey: t[tkey] for tkey, pkey in top}}, SETTINGS_KEY: SETTINGS_FORMAT},
        default_flow_style=False,
        sort_keys=False,
    )
    return SettingsError(
        f"Cannot tell what the policy in {path} was trained with:"
        + "".join(f"\n  {line}" for line in lines)
        + "\nSettle it in that file, then run again."
        + "\nIf the policy got the top-level values (a grid_search.py folder), replace the policy_params "
        + "block (or add one) with these lines:\n\n"
        + block
        + "\nIf it got only what policy_params already says (a main.py folder), add this line:\n\n"
        + f"{SETTINGS_KEY}: {SETTINGS_FORMAT}\n"
    )


def _describe(t: dict[str, Any], tkey: str, pkey: str) -> str:
    known, value = _main_reading(t, pkey)
    if pkey in (t.get("policy_params") or {}):
        main_value = f"{value!r} (policy_params.{pkey})"
    else:
        main_value = f"the policy's default{f' {value!r}' if known else ''} (not in policy_params)"
    return f"{tkey}: {t[tkey]!r} if grid_search.py wrote the file, {main_value} if main.py did"


def load_training_params(path: str, master_file: str) -> dict[str, Any]:
    """An experiment's ``training_params.yaml``, ready for a ``policy_params`` reader.

    For a setting at the top level there are two readings: ``grid_search.py``
    passed it to the policy, ``main.py`` passed only ``policy_params``.  Which
    holds is decided, in this order, by:

    1. ``settings_format: 2``: the ``main.py`` reading, by definition.
    2. Comment lines of the master config: a ``main.py`` copy.
    3. The parameters a finished run recorded (:func:`_recorded_params`): its
       value; none recorded means none was passed.
    4. Nothing, if both readings give the policy the same settings.

    Otherwise :class:`SettingsError`.  The file is not changed.
    """
    with open(path) as f:
        text = f.read()
    t = yaml.safe_load(text) or {}
    top = _top_level_settings(t)
    if not top:
        return t
    nested = dict(t.get("policy_params") or {})
    if t.get(SETTINGS_KEY, 0) >= SETTINGS_FORMAT:
        for tkey, pkey in top:
            if nested.get(pkey) != t[tkey]:
                logger.info("%s: top-level %s=%r is not passed to the policy", path, tkey, t[tkey])
        return t

    record = _recorded_params(os.path.dirname(path) or ".", t.get("policy_type", "hill_climbing"))
    record_file, recorded = record if record is not None else ("", {})
    trained = recorded.get("policy_params") or {}
    if _is_master_copy(text, master_file):
        for _, pkey in top:
            known, value = _main_reading(t, pkey)
            if pkey in trained and known and trained[pkey] != value:
                logger.warning(
                    "%s is a main.py copy of the master config, so the policy gets %s=%r; %s recorded %r.",
                    path,
                    pkey,
                    value,
                    record_file,
                    trained[pkey],
                )
        return t

    if record is None:
        differ = [(tkey, pkey) for tkey, pkey in top if _main_reading(t, pkey) != (True, t[tkey])]
        if differ:
            raise _refusal(path, t, top, [_describe(t, *pair) for pair in differ])
        return t

    params = dict(nested)
    unsettled = []
    for tkey, pkey in top:
        if pkey not in trained:
            continue
        value = trained[pkey]
        if pkey in nested and nested[pkey] != value:
            if value != t[tkey]:
                unsettled.append(
                    f"{tkey} is {t[tkey]!r} at the top level, policy_params.{pkey} is {nested[pkey]!r}, "
                    f"and {record_file} recorded {value!r}"
                )
            else:
                logger.warning(
                    "%s: the policy gets %s=%r, as %s recorded; policy_params.%s=%r is NOT used. If you set "
                    "it by hand to apply, add the line '%s: %d' to the file.",
                    path,
                    pkey,
                    value,
                    record_file,
                    pkey,
                    nested[pkey],
                    SETTINGS_KEY,
                    SETTINGS_FORMAT,
                )
        params[pkey] = value
    if unsettled:
        raise _refusal(path, t, top, unsettled)
    if params == nested:
        return t
    logger.info(
        "%s: policy settings according to %s: %s",
        path,
        record_file,
        ", ".join(f"{k}={v!r}" for k, v in params.items() if k not in nested or nested[k] != v),
    )
    return {**t, "policy_params": params}


# ---------------------------------------------------------------------------
# Finding an experiment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Experiment:
    """Where an experiment is (or will be created)."""

    path: str
    name: str
    #: Track/map override to use: ``--track``, else the one the folder was made with
    #: when its ``training_params.yaml`` does not say (``main.py --track`` is not saved).
    track: str | None
    exists: bool
    #: The master configs may be copied into it: it is where a new run of this name goes.
    may_start: bool = False
    #: :func:`load_training_params` of an existing folder, None for one without the file.
    params: dict[str, Any] | None = None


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
    try:
        with open(params_file) as f:
            params = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None  # whoever reads the settings says so; long_run.py restores such a file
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


#: ``experiments/<dir>`` names that differ from their ``--game``.
_GAME_DIRS = {"assetto_corsa": "assetto"}


def _check_game(adapter: Any, path: str) -> None:
    """Refuse a directory that holds another game's experiment."""
    game = None
    for full in (os.path.abspath(path), os.path.realpath(path)):
        parts = full.split(os.sep)
        for i in range(len(parts) - 2, -1, -1):
            if parts[i] == "experiments":
                name = _GAME_DIRS.get(parts[i + 1], parts[i + 1])
                if name in GAME_ADAPTERS and name != adapter.name:
                    raise ExperimentLookupError(
                        f"{path} is a {name} experiment, not a {adapter.name} one: pass --game {name}."
                    )
                game = name if name == adapter.name else game
                break
    if game is None and os.path.isfile(os.path.join(path, "training_params.yaml")):
        with open(os.path.join(path, "training_params.yaml")) as f:
            saved = str((yaml.safe_load(f) or {}).get("game") or "")
        saved = _GAME_DIRS.get(saved, saved)
        if saved and saved != adapter.name:
            raise ExperimentLookupError(f"{path} was saved by --game {saved}, not {adapter.name}: pass --game {saved}.")


def find_experiment(
    adapter: Any,
    experiment: str,
    track: str | None,
    *,
    must_exist: bool = False,
    read_settings: bool = True,
    base: str = "",
) -> Experiment:
    """Resolve *experiment*, a name or the path of an experiment directory.

    A name is looked up under every policy type and track of the game (only
    under *track* when given).  One match is used; several are refused and
    listed.  Without a match the run is new, in the folder the master config
    gives; ``must_exist`` (evaluation and the like) refuses instead.
    *base* is the directory that holds ``experiments/``, default the current one.

    Everything that can refuse an existing folder is checked here, before a
    caller writes to it; ``read_settings=False`` (nothing is built from it)
    leaves its settings unread.
    """
    master_file = os.path.join(base, adapter.config_dir, "training_params.yaml")

    def _opened(path: str, name: str, *, may_start: bool) -> Experiment:
        params_file = os.path.join(path, "training_params.yaml")
        params = None
        if read_settings and os.path.isfile(params_file):
            params = load_training_params(params_file, master_file)
        folder_track = _folder_track(adapter, path, track, base)
        return Experiment(path, name, folder_track, True, may_start, params)

    for path in (experiment, os.path.join(base, experiment)):
        if os.path.isfile(os.path.join(path, "training_params.yaml")):
            path = os.path.normpath(path)
            _check_game(adapter, path)
            return _opened(path, os.path.basename(path), may_start=False)
        if os.path.isdir(path) and (os.path.isabs(experiment) or os.sep in experiment):
            runs = _runs_in(path)
            if runs:
                raise ExperimentLookupError(
                    f"{experiment} is a grid-search folder holding several runs; pass one of:{_listing(runs)}"
                )
    if is_directory_argument(experiment):
        if os.path.isdir(experiment):
            raise ExperimentLookupError(
                f"{experiment} has no training_params.yaml, so it cannot be opened as an experiment. "
                "Put that file back in the folder, then run again."
            )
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
        _check_game(adapter, found[0])
        at_default = os.path.realpath(found[0]) == os.path.realpath(default)
        if not at_default and not os.path.isfile(os.path.join(found[0], "training_params.yaml")):
            raise ExperimentLookupError(
                f"{found[0]} holds a saved policy but no training_params.yaml, so its policy_type is unknown. "
                "Restore that file, or use another name."
            )
        logger.info("Using the existing experiment %s", found[0])
        result = _opened(found[0], experiment, may_start=at_default)
        if not must_exist and result.params is not None:
            _warn_policy_type(result, master)
        return result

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
    return Experiment(os.path.normpath(default), experiment, track, os.path.isdir(default), may_start=True)


def _warn_policy_type(found: Experiment, master: dict) -> None:
    policy_type = (found.params or {}).get("policy_type", "hill_climbing")
    master_type = master.get("policy_type", "hill_climbing")
    if policy_type != master_type:
        logger.warning(
            "Continuing %s, a %r run, although the master config's policy_type is %r. For a new %r run use "
            "another name; --re-initialize starts this folder over, still as %r.",
            found.path,
            policy_type,
            master_type,
            master_type,
            policy_type,
        )
