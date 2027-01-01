"""Generic control policies, parameterised by observation spec and action space.

Game integrations inject an ObsSpec and action definitions at construction time
so the framework layer never imports from games/.

BasePolicy           — abstract base class for all policies
WeightedLinearPolicy — trainable linear policy; weights stored in YAML
NeuralNetPolicy      — small MLP policy; trained via hill-climbing
QTablePolicy         — shared base for tabular Q-learning policies
EpsilonGreedyPolicy  — Q-table with epsilon-greedy exploration
UCBQPolicy           — Q-table with UCB1 action selection (formerly "mcts")
GeneticPolicy        — population of WeightedLinearPolicy, evolutionary training
"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
import yaml

from framework.action_head import action_head_names, pick_action, scored_table
from framework.fsio import atomic_path
from framework.obs_fingerprint import obs_fingerprint_diffs
from framework.obs_spec import ObsSpec

logger = logging.getLogger(__name__)


# Most distinct states a tabular policy keeps by default; least-recently-used
# states are evicted past it (#536).  Large observations get fewer: see
# resolve_max_states.
_MAX_QTABLE_ENTRIES = 500_000

# What a table under the default cap may take at its peak, saving included (#679).
_DEFAULT_QTABLE_BYTES = 1_000_000_000

# Default bins per feature for the tabular policies.  Even, so that zero is a bin
# edge and the sign of every feature is part of the state.
DEFAULT_N_BINS = 4

# Version of the state keys in ``*_qtable.npz``.  Bump it whenever _discretize_obs
# maps an observation differently: older tables are then refused, not reinterpreted.
QTABLE_STATE_ENCODING = 2


def _qtable_path(yaml_path: str) -> str:
    base, _ = os.path.splitext(yaml_path)
    return base + "_qtable.npz"


def _pack_table(table: dict, width: int, dtype, key_dtype) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ``{state_tuple: value}`` into (integer keys[N, D], values[N, width]).

    Both arrays are filled in place: no intermediate list of the keys or values.
    """
    if not table:
        return np.zeros((0, 0), dtype=key_dtype), np.zeros((0, width), dtype=dtype)
    keys = np.empty((len(table), len(next(iter(table)))), dtype=key_dtype)
    vals = np.empty((len(table), width), dtype=dtype)
    for i, (key, value) in enumerate(table.items()):
        keys[i] = key
        vals[i] = value
    return keys, vals


def save_qtable_npz(
    path: str, q_table: dict, n_sa: dict, n_s: dict, n_actions: int, *, n_bins: int | None = None
) -> None:
    """Write the three tabular-policy tables as a pickle-free ``.npz``.

    *n_bins* says the keys come from :func:`_discretize_obs` with that many bins.
    Without it the file records no state encoding and the policies refuse it.
    """
    # Bin numbers fit in two bytes; tables of unknown origin keep four.
    key_dtype = np.int16 if n_bins is not None and n_bins <= np.iinfo(np.int16).max else np.int32
    qk, qv = _pack_table(q_table, n_actions, np.float32, key_dtype)
    nk, nv = _pack_table(n_sa, n_actions, np.float32, key_dtype)
    sk, sv = _pack_table(n_s, 1, np.int64, key_dtype)
    tmp = path + ".tmp.npz"  # np.savez appends .npz unless already present
    binning = {} if n_bins is None else {"state_encoding": QTABLE_STATE_ENCODING, "n_bins": n_bins}
    np.savez(tmp, q_keys=qk, q_vals=qv, n_sa_keys=nk, n_sa_vals=nv, n_s_keys=sk, n_s_vals=sv[:, 0], **binning)
    os.replace(tmp, path)


_REFUSED_TABLE_ADVICE = (
    "Train under a new experiment name, or pass --re-initialize (the saved policy is moved to "
    "discarded/<timestamp>/ in the experiment directory). See CHANGELOG.md."
)


class QTableRefused(ValueError):
    """A saved Q-table that cannot be continued.

    *reason* says why, without the advice on what to do with a run's own table.
    """

    def __init__(self, reason: str, advice: str = _REFUSED_TABLE_ADVICE) -> None:
        super().__init__(f"{reason} {advice}".rstrip())
        self.reason = reason


def _state_peak_bytes(dim: int, n_actions: int) -> int:
    """Estimated peak memory of one stored state while its table is being saved."""
    # Held: the key tuple, the Q and visit-count arrays and three dict entries.
    held = 8 * dim + 8 * n_actions + 500
    # Added by save_qtable_npz: three int16 key arrays, two float32 value arrays, the counts
    # and np.savez's write buffer (measured: at most 7.4 bytes per feature, rounded up to 8).
    return held + 8 * dim + 8 * n_actions + 100


def resolve_max_states(max_states: int | None, dim: int, n_actions: int) -> int:
    """The state cap for a table over *dim* features and *n_actions* actions.

    ``None`` derives it from _DEFAULT_QTABLE_BYTES, at most _MAX_QTABLE_ENTRIES.
    An explicit value is kept, unless its table could not fit in the memory
    this process may use (ValueError).
    """
    per_state = _state_peak_bytes(dim, n_actions)
    if max_states is None:
        return max(2, min(_MAX_QTABLE_ENTRIES, _DEFAULT_QTABLE_BYTES // per_state))
    if max_states < 2:
        raise ValueError(f"max_states must be >= 2, got {max_states}")
    from framework import cmaes  # imports this module

    limit = cmaes._memory_limit_bytes()
    needed = int(max_states) * per_state
    if limit is not None and needed > limit:
        raise ValueError(
            f"A Q-table of max_states={max_states:,} states over {dim:,} features and {n_actions} actions needs "
            f"about {needed / 2**30:,.1f} GiB while it is saved, more than the {limit / 2**30:,.1f} GiB of memory "
            "this process may use. Lower policy_params max_states, or leave it out to have it derived from the "
            "observation size."
        )
    return int(max_states)


def check_saved_qtable(
    weights_file: str, obs_spec: ObsSpec, n_actions: int, n_bins: int, max_states: int | None
) -> None:
    """Raise ValueError if the table saved next to *weights_file* cannot be continued.

    Reads only, so it can run before anything is written.  A table without an
    observation-scale record cannot be compared with *obs_spec* and passes.
    """
    table_path = _qtable_path(weights_file)
    if not os.path.exists(table_path):
        legacy = os.path.splitext(table_path)[0] + ".pkl"
        if os.path.exists(legacy):
            raise QTableRefused(
                f"Cannot load the legacy Q-table {legacy}: its states were formed another way than this version "
                "forms them."
            )
        return
    check_qtable_binning(table_path, n_bins)
    # The learner state under resume/ is described by the record beside the champion.
    parent, name = os.path.split(weights_file)
    if os.path.basename(parent) == "resume":
        weights_file = os.path.join(os.path.dirname(parent), name)
    diffs = obs_fingerprint_diffs(weights_file, obs_spec)
    if diffs:
        listed = ", ".join(diffs[:8]) + (f", and {len(diffs) - 8} more" if len(diffs) > 8 else "")
        raise QTableRefused(
            f"Cannot load the saved Q-table {table_path}: it was built with other observation features or scales "
            f"({listed}), so its entries would be looked up under the wrong states."
        )
    cap = resolve_max_states(max_states, obs_spec.dim, n_actions)
    if max_states is None:
        with np.load(table_path, allow_pickle=False) as data:
            saved = len(data["q_vals"])
        if saved > cap:
            raise QTableRefused(
                f"The saved Q-table {table_path} holds {saved:,} states, more than the default cap of {cap:,} for "
                f"this observation. Set policy_params max_states: {saved} to continue it, or a lower value to drop "
                "the oldest states.",
                advice="",
            )


def check_qtable_binning(table_path: str, n_bins: int) -> None:
    """Raise ValueError unless the keys in *table_path* are states as *n_bins* forms them today."""
    with np.load(table_path, allow_pickle=False) as data:
        encoding = int(data["state_encoding"]) if "state_encoding" in data.files else 1
        saved_bins = int(data["n_bins"]) if "n_bins" in data.files else None
    if encoding != QTABLE_STATE_ENCODING:
        raise QTableRefused(
            f"Cannot load the saved Q-table {table_path}: it forms states in another way than this version "
            f"(state encoding {encoding}, now {QTABLE_STATE_ENCODING}), so its entries would be looked up under "
            "the wrong states."
        )
    if saved_bins != n_bins:
        raise QTableRefused(
            f"Cannot load the saved Q-table {table_path}: it was built with n_bins={saved_bins}, but "
            f"n_bins={n_bins} is configured. Set n_bins: {saved_bins} in policy_params to continue it."
        )


def load_qtable_npz(path: str, n_actions: int | None = None) -> tuple[dict, dict, dict]:
    """Inverse of :func:`save_qtable_npz`; never unpickles.

    With *n_actions*, a table whose row width differs is rejected.
    """
    with np.load(path, allow_pickle=False) as data:
        if n_actions is not None and data["q_vals"].shape[1] != n_actions:
            raise ValueError(f"{path}: Q-table has {data['q_vals'].shape[1]} actions, expected {n_actions}")
        # The three tables share one tuple per state, as they do while training.
        seen: dict[tuple, tuple] = {}

        def keys(name: str) -> Iterator[tuple]:
            # data[name] is read here, not on first use: a pickled array is refused before anything else.
            return (seen.setdefault(key, key) for key in (tuple(row.tolist()) for row in data[name]))

        q = {k: v.copy() for k, v in zip(keys("q_keys"), data["q_vals"])}
        n_sa = {k: v.copy() for k, v in zip(keys("n_sa_keys"), data["n_sa_vals"])}
        n_s = {k: int(v) for k, v in zip(keys("n_s_keys"), data["n_s_vals"])}
    return q, n_sa, n_s


# ---------------------------------------------------------------------------
# BasePolicy
# ---------------------------------------------------------------------------


class BasePolicy(ABC):
    """Abstract base class for all driving policies."""

    POLICY_TYPE: ClassVar[str] = ""  # "" = abstract, not registrable
    LOOP_TYPE: ClassVar[str] = "hill_climbing"  # hill_climbing|q_learning|cmaes|genetic
    VALID_POLICY_PARAMS: ClassVar[frozenset[str]] = frozenset()

    @abstractmethod
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Select action given observation array."""

    @abstractmethod
    def to_cfg(self) -> dict:
        """Return a YAML-serializable dict representing this policy's state."""

    def update(
        self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool, **kwargs
    ) -> None:
        """Per-step feedback from the environment.  No-op for non-online policies."""

    def on_episode_start(self, **kwargs) -> None:
        """Called once per episode, before the first action the policy chooses.

        Override to reset episode-scoped hidden state (e.g. LSTM h/c).
        The ``info`` dict from ``env.reset()`` (after a warm-up, the one from
        the last warm-up step) is forwarded as ``info=`` when available, so
        policies can prime their internal state (e.g. available-actions
        masks) before the first action is sampled.
        No-op by default.
        """

    def on_episode_end(self) -> None:
        """Called once at the end of each episode.  No-op by default."""

    def set_evaluation(self) -> str | None:
        """Switch this instance to evaluation: no exploration, no learning.

        Called on a saved champion that is scored or watched, never in training,
        and one way.  Saved settings (``epsilon``, ...) are left as they are.

        Returns a description of the action choice for the evaluation output, or
        ``None`` (the default) for a policy that acts deterministically anyway.
        A policy that stays stochastic in evaluation must say so here.
        """
        return None

    def save(self, path: str) -> None:
        """Write to_cfg() to YAML at path."""
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    def save_trainer_state(self, path: str) -> None:
        """Persist trainer-internal state (e.g. CMA-ES distribution, DQN replay buffer).
        No-op for policies with no persistent trainer state beyond the champion weights."""

    def load_trainer_state(self, path: str) -> None:
        """Restore trainer-internal state from *path*.
        No-op for policies with no persistent trainer state."""

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        """Return ``(True, None)`` if this policy works with the named game,
        or ``(False, migration_hint)`` otherwise.

        Default: compatible with every game.  Override on policies whose
        action encoding is structurally wrong for a given game (e.g. the
        continuous steer/accel/brake framework policies vs SC2's multi-head
        ``[fn_idx, x, y, queue]`` encoding).
        """
        return True, None

    @classmethod
    def _validate_params(cls, policy_params: dict[str, Any]) -> None:
        if not cls.VALID_POLICY_PARAMS:
            return
        user_keys = {k for k in policy_params if not k.startswith("_")}
        unknown = sorted(user_keys - cls.VALID_POLICY_PARAMS)
        if unknown:
            raise ValueError(
                f"policy_params contains keys that have no effect for "
                f"policy_type={cls.POLICY_TYPE!r}: {unknown}. "
                f"Valid keys: {sorted(cls.VALID_POLICY_PARAMS)}."
            )

    @classmethod
    def make(cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize) -> BasePolicy:
        cls._validate_params(policy_params)
        return cls._construct_or_resume(
            obs_spec=obs_spec,
            head_names=head_names,
            discrete_actions=discrete_actions,
            weights_file=weights_file,
            policy_params=policy_params,
            re_initialize=re_initialize,
        )

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> BasePolicy:
        raise NotImplementedError("Subclass must override _construct_or_resume or make")


# ---------------------------------------------------------------------------
# Behaviour-cloned trainer state
# ---------------------------------------------------------------------------

# What a warm start takes from a clone: docs/framework/bc_adapter.md.
_CLONE_KEY = "bc_clone"


def mark_clone_trainer_state(path: str) -> None:
    """Mark the trainer state at *path* as a behaviour clone's: no run has adapted it.

    The run's own ``save_trainer_state`` drops the mark.
    """
    with np.load(path) as data:
        if _CLONE_KEY in data.files:
            return
        arrays = {name: data[name] for name in data.files}
    with atomic_path(path) as tmp:
        np.savez_compressed(tmp, **arrays, **{_CLONE_KEY: np.bool_(True)})


def is_clone_trainer_state(path: str) -> bool:
    """True if *path* holds trainer state as behaviour cloning wrote it."""
    if not os.path.exists(path):
        return False
    with np.load(path) as data:
        return _CLONE_KEY in data.files


def warn_unmarked_clone(weights_file: str, key: str, saved: float, built_with: float, configured: float) -> None:
    """Warn if unmarked saved state looks like an older clone's, so *configured* is not used.

    Call for state without the clone mark only.
    """
    summary = os.path.join(os.path.dirname(os.path.abspath(weights_file)), "bc_summary.json")
    if saved == built_with and configured != built_with and os.path.exists(summary):
        logger.warning(
            "%s starts from the saved %s=%s, not the configured %s.  If this folder has not trained since "
            "--bc, run --bc again to use the configured value (a grid search can instead take a copy of the "
            "clone from another folder).",
            os.path.dirname(weights_file),
            key,
            saved,
            configured,
        )


# ---------------------------------------------------------------------------
# Policy registry
# ---------------------------------------------------------------------------

POLICY_REGISTRY: dict[str, type[BasePolicy]] = {}


def register_policy(cls: type[BasePolicy]) -> type[BasePolicy]:
    if not cls.POLICY_TYPE:
        raise ValueError(f"{cls.__name__} must set POLICY_TYPE before @register_policy")
    if cls.POLICY_TYPE in POLICY_REGISTRY:
        existing = POLICY_REGISTRY[cls.POLICY_TYPE]
        raise ValueError(f"Duplicate policy_type {cls.POLICY_TYPE!r}: {existing.__name__} vs {cls.__name__}")
    POLICY_REGISTRY[cls.POLICY_TYPE] = cls
    return cls


def start_evaluation(policy: Any) -> str | None:
    """``policy.set_evaluation()``, or ``None`` for a champion that is not a :class:`BasePolicy`."""
    set_evaluation = getattr(policy, "set_evaluation", None)
    note = set_evaluation() if callable(set_evaluation) else None
    return note if isinstance(note, str) else None


def trainer_state_path(weights_file: str) -> str:
    """Canonical path for a policy's trainer-state .npz file."""
    return os.path.join(os.path.dirname(os.path.abspath(weights_file)), "trainer_state.npz")


# ---------------------------------------------------------------------------
# Game/policy compatibility
# ---------------------------------------------------------------------------

# Maps game_name → {policy_type: suggested_alternative} for games whose action
# encoding is incompatible with the continuous steer/accel/brake policies.
# Populated at adapter import time via register_continuous_action_incompatible().
_CONTINUOUS_ACTION_INCOMPATIBLE_GAMES: dict[str, dict[str, str]] = {}
# Optional per-game restriction of the above to specific policy types (absent = all).
_CONTINUOUS_ACTION_ONLY: dict[str, frozenset[str]] = {}
# Optional per-game replacement for the default explanation in the error.
_CONTINUOUS_ACTION_REASONS: dict[str, str] = {}


def register_continuous_action_incompatible(
    game_name: str,
    alternatives: dict[str, str] | None = None,
    *,
    only: frozenset[str] | set[str] | None = None,
    reason: str | None = None,
) -> None:
    """Register a game incompatible with continuous steer/accel/brake policies.

    Call this once at adapter module level (it runs on first import, before
    any compatibility checks run).  ``alternatives`` maps policy_type strings
    to their game-specific replacement so the error hint can name the right
    alternative (e.g. ``{"hill_climbing": "sc2_genetic"}``).

    By default every policy that calls :func:`check_continuous_action_compatible`
    is rejected for *game_name*.  Pass ``only`` (a set of policy_type strings) to
    reject just those, leaving the others (e.g. table-based policies that pick
    rows of ``discrete_actions``) allowed.  ``reason`` replaces the default
    explanation (the steer/accel/brake one) in the error message.
    """
    _CONTINUOUS_ACTION_INCOMPATIBLE_GAMES[game_name] = alternatives or {}
    if only is None:
        _CONTINUOUS_ACTION_ONLY.pop(game_name, None)
    else:
        _CONTINUOUS_ACTION_ONLY[game_name] = frozenset(only)
    if reason is None:
        _CONTINUOUS_ACTION_REASONS.pop(game_name, None)
    else:
        _CONTINUOUS_ACTION_REASONS[game_name] = reason


def _incompatible_continuous_action(game_name: str, alternative: str | None) -> tuple[bool, str]:
    """Return the ``(False, hint)`` pair for a continuous-action policy incompatibility."""
    msg = _CONTINUOUS_ACTION_REASONS.get(game_name) or (
        "This policy uses the continuous steer/accel/brake action encoding "
        "(first head clipped to [-1, 1], the rest thresholded to binary), "
        f"which does not match game {game_name!r}'s action space."
    )
    if alternative:
        msg += f"  Use {alternative!r} instead."
    return False, msg


def check_continuous_action_compatible(game_name: str, policy_type: str) -> tuple[bool, str | None]:
    """Return ``(True, None)`` unless *game_name* has registered itself as
    incompatible with continuous steer/accel/brake policies.

    Called by both framework policies and game-specific policy thin-wrappers
    so they all share a single incompatibility registry.
    """
    alts = _CONTINUOUS_ACTION_INCOMPATIBLE_GAMES.get(game_name)
    if alts is not None:
        only = _CONTINUOUS_ACTION_ONLY.get(game_name)
        if only is not None and policy_type not in only:
            return True, None
        return _incompatible_continuous_action(game_name, alts.get(policy_type))
    return True, None


# ---------------------------------------------------------------------------
# WeightedLinearPolicy
# ---------------------------------------------------------------------------

#: ``policy_params`` keys that change what a linear policy's weights mean.  Both
#: default to off; a weights file written with one on records it (issue #661).
LINEAR_OUTPUT_KEYS = ("bias_term", "proportional_pedals")


def check_linear_output(cfg: dict, bias_term: bool, proportional_pedals: bool, source: str) -> None:
    """Raise if saved linear weights were written for other output options than asked."""
    asked = {"bias_term": bias_term, "proportional_pedals": proportional_pedals}
    saved = {k: bool(cfg.get(k, False)) for k in LINEAR_OUTPUT_KEYS}
    if saved != asked:
        raise ValueError(
            f"{source}: weights were saved with {saved} but policy_params asks for {asked}. "
            "Set policy_params to match the file, or pass --re-initialize."
        )


def check_score_head_weights(cfg: dict, head_names: list[str], source: str) -> None:
    """Raise unless saved linear weights have exactly one head per action of a score head."""
    saved = sorted(k.removesuffix("_weights") for k in cfg if k.endswith("_weights"))
    if saved != sorted(head_names):
        raise ValueError(
            f"{source}: saved weights have {len(saved)} output heads ({', '.join(saved[:3]) or 'none'}"
            f"{', ...' if len(saved) > 3 else ''}) but this game needs one per action "
            f"({len(head_names)}: {head_names[0]} to {head_names[-1]}). Train under a new experiment name, "
            "or pass --re-initialize."
        )


def _score_head_actions(discrete_actions: Any, policy_params: dict) -> np.ndarray | None:
    """The table of a linear policy's score head, or None for the ordinary output."""
    actions = scored_table(discrete_actions)
    if actions is not None and policy_params.get("proportional_pedals"):
        raise ValueError("policy_params.proportional_pedals does not apply to a game with one output per action")
    return actions


@register_policy
class WeightedLinearPolicy(BasePolicy):
    """
    Linear policy with one output head per entry in head_names.

    Output convention:
        head_names[0]  → clipped to [-1, 1]   (continuous, e.g. steering)
        head_names[1:] → thresholded at 0      (binary on/off, e.g. accel, brake)

    With ``proportional_pedals`` heads 1.. are clipped to [0, 1] instead, and
    with ``bias_term`` every head gets one more weight (``bias``) added to its
    score.  Both are off by default.

    Weights are stored as {head}_weights in YAML; existing TMNF files
    (steer_weights / accel_weights / brake_weights) are byte-compatible.

    With *actions* (a score head, :mod:`framework.action_head`) there is one head
    ``action_<i>`` per row, *head_names* is ignored, and the output is the row
    whose weighted sum is highest.

    Construct via:
        WeightedLinearPolicy(obs_spec, head_names, weights_file)
        WeightedLinearPolicy.from_cfg(cfg, obs_spec, head_names)
    """

    POLICY_TYPE = "hill_climbing"
    LOOP_TYPE = "hill_climbing"
    # Empty = not validated, so the two output options are read but not listed.
    VALID_POLICY_PARAMS: ClassVar[frozenset[str]] = frozenset()

    # Class defaults so instances built with ``object.__new__`` have them.
    _bias_term: bool = False
    _proportional_pedals: bool = False
    _actions: np.ndarray | None = None

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        return check_continuous_action_compatible(game_name, cls.POLICY_TYPE)

    def __init__(
        self,
        obs_spec: ObsSpec,
        head_names: list[str],
        weights_file: str | None = None,
        *,
        bias_term: bool = False,
        proportional_pedals: bool = False,
        actions: np.ndarray | None = None,
    ) -> None:
        self._bias_term = bool(bias_term)
        self._proportional_pedals = bool(proportional_pedals)
        self._actions = actions
        self._obs_spec = obs_spec
        self._head_names = list(head_names) if actions is None else action_head_names(actions)
        self._weights_file = weights_file
        if weights_file is not None:
            cfg = self._load_or_init()
            logger.info("[WeightedLinearPolicy] loaded weights from %s", weights_file)
        else:
            cfg = self._init_random()
        self._apply_cfg(cfg)

    @classmethod
    def from_cfg(
        cls,
        cfg: dict,
        obs_spec: ObsSpec,
        head_names: list[str],
        *,
        bias_term: bool = False,
        proportional_pedals: bool = False,
        actions: np.ndarray | None = None,
    ) -> WeightedLinearPolicy:
        """Create a policy from a weights dict (not backed by a file)."""
        obj = object.__new__(cls)
        obj._bias_term = bool(bias_term)
        obj._proportional_pedals = bool(proportional_pedals)
        obj._weights_file = None
        obj._obs_spec = obs_spec
        obj._actions = actions
        obj._head_names = list(head_names) if actions is None else action_head_names(actions)
        obj._apply_cfg(cfg)
        return obj

    # ------------------------------------------------------------------
    # Weights dict I/O
    # ------------------------------------------------------------------

    def to_cfg(self) -> dict:
        names = self._weight_names()
        cfg: dict = {
            f"{h}_weights": {n: float(self._weights[h][i]) for i, n in enumerate(names)} for h in self._head_names
        }
        cfg.update(self._output_flags())
        return cfg

    def _weight_names(self) -> list[str]:
        """Names of one head's weights: the observation features, then ``bias``."""
        return [*self._obs_spec.names, *(["bias"] if self._bias_term else [])]

    def _output_flags(self) -> dict:
        """The output options that are on (none: the file format is unchanged)."""
        flags = {"bias_term": self._bias_term, "proportional_pedals": self._proportional_pedals}
        return {k: True for k, v in flags.items() if v}

    def save(self, path: str) -> None:
        with atomic_path(path) as tmp, open(tmp, "w") as f:
            yaml.dump(self.to_cfg(), f, default_flow_style=False, sort_keys=False)

    # ------------------------------------------------------------------
    # Mutation / flat-weight interface
    # ------------------------------------------------------------------

    def to_flat(self) -> np.ndarray:
        """Return all head weights concatenated as a single float32 vector."""
        return np.concatenate([self._weights[h] for h in self._head_names])

    def with_flat(self, flat: np.ndarray) -> WeightedLinearPolicy:
        """Return a new policy with weights replaced by a flat vector."""
        n = self._obs_spec.dim + int(self._bias_term)
        obj = object.__new__(type(self))
        obj._bias_term = self._bias_term
        obj._proportional_pedals = self._proportional_pedals
        obj._obs_spec = self._obs_spec
        obj._head_names = self._head_names
        obj._actions = self._actions
        obj._weights_file = self._weights_file
        obj._weights = {}
        for i, head in enumerate(self._head_names):
            offset = i * n
            obj._weights[head] = flat[offset : offset + n].astype(np.float32).copy()
        return obj

    def mutated(self, scale: float = 0.1, share: float = 1.0) -> WeightedLinearPolicy:
        """Return a new policy with Gaussian perturbation applied to a random subset of weights.

        share: probability [0, 1] that each individual weight is perturbed.
               1.0 = all weights mutated (original behaviour).
        """
        rng = np.random.default_rng()
        obj = object.__new__(type(self))
        obj._bias_term = self._bias_term
        obj._proportional_pedals = self._proportional_pedals
        obj._obs_spec = self._obs_spec
        obj._head_names = self._head_names
        obj._actions = self._actions
        obj._weights_file = self._weights_file
        obj._weights = {}
        for head, w in self._weights.items():
            if share >= 1.0:
                mask = np.ones(len(w), dtype=bool)
            else:
                mask = rng.random(len(w)) < share
            noise = rng.normal(0.0, scale, len(w)).astype(np.float32)
            obj._weights[head] = w + noise * mask
        return obj

    # ------------------------------------------------------------------
    # Callable interface
    # ------------------------------------------------------------------

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        norm_obs = obs / self._obs_spec.scales
        outputs = []
        for i, head in enumerate(self._head_names):
            w = self._weights[head]
            if self._bias_term:
                score = float(np.dot(w[:-1], norm_obs)) + float(w[-1])
            else:
                score = float(np.dot(w, norm_obs))
            if self._actions is not None:
                outputs.append(score)
            elif i == 0:
                outputs.append(float(np.clip(score, -1.0, 1.0)))  # continuous head
            elif self._proportional_pedals:
                outputs.append(float(np.clip(score, 0.0, 1.0)))
            else:
                outputs.append(1.0 if score > 0.0 else 0.0)  # binary head
        if self._actions is not None:
            return pick_action(self._actions, outputs)
        return np.array(outputs, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_cfg(self, cfg: dict) -> None:
        names = self._weight_names()
        self._weights = {}
        for head in self._head_names:
            key = f"{head}_weights"
            head_cfg = cfg.get(key, {})
            self._weights[head] = np.array(
                [float(head_cfg.get(n, 0.0)) for n in names],
                dtype=np.float32,
            )

    def _load_or_init(self) -> dict:
        names = self._obs_spec.names
        if os.path.exists(self._weights_file):
            with open(self._weights_file) as f:
                cfg = yaml.safe_load(f) or {}
            if not isinstance(cfg, dict):
                logger.warning(
                    "[WeightedLinearPolicy] invalid weights config in %s; expected a mapping, got %s. "
                    "Using empty config.",
                    self._weights_file,
                    type(cfg).__name__,
                )
                cfg = {}
            if cfg:
                check_linear_output(cfg, self._bias_term, self._proportional_pedals, self._weights_file)
            if self._actions is not None:
                check_score_head_weights(cfg, self._head_names, self._weights_file)
            first_key = f"{self._head_names[0]}_weights"
            loaded_dim = len([n for n in cfg.get(first_key, {}) if n != "bias"])
            if loaded_dim != len(names):
                logger.warning(
                    "[WeightedLinearPolicy] loaded weights dim=%d doesn't match obs_dim=%d; "
                    "new features initialised to 0.0 → %s",
                    loaded_dim,
                    len(names),
                    self._weights_file,
                )
            return cfg
        return self._init_random()

    def _init_random(self) -> dict:
        names = self._weight_names()
        rng = np.random.default_rng()
        cfg: dict = {f"{h}_weights": {n: float(rng.standard_normal()) for n in names} for h in self._head_names}
        cfg.update(self._output_flags())
        if self._weights_file is not None:
            with atomic_path(self._weights_file) as tmp, open(tmp, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
            logger.info("[WeightedLinearPolicy] initialised random weights → %s", self._weights_file)
        return cfg

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> WeightedLinearPolicy:
        # Starting over: leave the old file alone (train_rl moves it aside, then saves this policy).
        hold_back = re_initialize and os.path.exists(weights_file)
        actions = _score_head_actions(discrete_actions, policy_params)
        policy = cls(
            obs_spec,
            head_names,
            None if hold_back else weights_file,
            bias_term=policy_params.get("bias_term", False),
            proportional_pedals=policy_params.get("proportional_pedals", False),
            actions=actions,
        )
        policy._weights_file = weights_file
        return policy


# ---------------------------------------------------------------------------
# NeuralNetPolicy
# ---------------------------------------------------------------------------


@register_policy
class NeuralNetPolicy(BasePolicy):
    """
    Small MLP policy trained via hill-climbing (same loop as WeightedLinearPolicy).

    Architecture: obs → Linear → ReLU → ... → Linear(action_dim)
    Output: [out[0] via tanh, out[1:] via step (1 if > 0 else 0)]; with *actions*
    (a score head, :mod:`framework.action_head`) ``action_dim`` is their number and
    the output is the row whose network output is highest.
    Pure numpy, no external ML framework required.
    Weights serialized to YAML as nested lists.
    """

    POLICY_TYPE = "neural_net"
    LOOP_TYPE = "hill_climbing"
    VALID_POLICY_PARAMS: ClassVar[frozenset] = frozenset({"hidden_sizes"})
    _actions: np.ndarray | None = None

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        return check_continuous_action_compatible(game_name, cls.POLICY_TYPE)

    def __init__(
        self,
        obs_spec: ObsSpec,
        action_dim: int = 3,
        hidden_sizes: list[int] | None = None,
        *,
        actions: np.ndarray | None = None,
    ) -> None:
        if actions is not None:
            action_dim = len(actions)
        self._actions = actions
        self._obs_spec = obs_spec
        self._action_dim = action_dim
        self._hidden = list(hidden_sizes or [16, 16])
        layer_dims = [obs_spec.dim] + self._hidden + [action_dim]
        rng = np.random.default_rng()
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        for i in range(len(layer_dims) - 1):
            fan_in = layer_dims[i]
            w = rng.standard_normal((layer_dims[i + 1], fan_in)).astype(np.float32)
            w *= np.sqrt(2.0 / fan_in)  # He init
            b = np.zeros(layer_dims[i + 1], dtype=np.float32)
            self._weights.append(w)
            self._biases.append(b)

    @classmethod
    def from_cfg(cls, cfg: dict, obs_spec: ObsSpec, *, actions: np.ndarray | None = None) -> NeuralNetPolicy:
        if actions is not None:
            n_out = len(cfg["biases"][-1]) if cfg.get("biases") else 0
            n_in = len(cfg["weights"][0][0]) if cfg.get("weights") else 0
            if n_out != len(actions) or n_in != obs_spec.dim:
                raise ValueError(
                    f"Saved neural_net weights have {n_in} inputs and {n_out} outputs; this game needs "
                    f"{obs_spec.dim} inputs and one output per action ({len(actions)}). Train under a new "
                    "experiment name, or pass --re-initialize."
                )
        obj = object.__new__(cls)
        obj._actions = actions
        obj._obs_spec = obs_spec
        obj._action_dim = len(cfg["biases"][-1]) if cfg.get("biases") else 3
        obj._hidden = cfg["hidden_sizes"]
        obj._weights = [np.array(w, dtype=np.float32) for w in cfg["weights"]]
        obj._biases = [np.array(b, dtype=np.float32) for b in cfg["biases"]]
        return obj

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs / self._obs_spec.scales).astype(np.float32)
        for i, (w, b) in enumerate(zip(self._weights, self._biases)):
            x = w @ x + b
            if i < len(self._weights) - 1:
                x = np.maximum(0.0, x)  # ReLU on all but output layer
        if self._actions is not None:
            return pick_action(self._actions, x)
        # Output: first dim tanh (continuous), rest step (binary)
        outputs = [float(np.tanh(x[0]))]
        for j in range(1, self._action_dim):
            outputs.append(1.0 if float(x[j]) > 0.0 else 0.0)
        return np.array(outputs, dtype=np.float32)

    def mutated(self, scale: float = 0.1, **_) -> NeuralNetPolicy:
        """Return a new policy with Gaussian noise added to all weights and biases."""
        rng = np.random.default_rng()
        obj = object.__new__(type(self))
        obj._obs_spec = self._obs_spec
        obj._actions = self._actions
        obj._action_dim = self._action_dim
        obj._hidden = self._hidden
        obj._weights = [w + rng.normal(0.0, scale, w.shape).astype(np.float32) for w in self._weights]
        obj._biases = [b + rng.normal(0.0, scale, b.shape).astype(np.float32) for b in self._biases]
        return obj

    def to_cfg(self) -> dict:
        return {
            "policy_type": "neural_net",
            "hidden_sizes": self._hidden,
            "action_dim": self._action_dim,
            "weights": [w.tolist() for w in self._weights],
            "biases": [b.tolist() for b in self._biases],
        }

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> NeuralNetPolicy:
        actions = scored_table(discrete_actions)
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as f:
                loaded_cfg = yaml.safe_load(f)
            cfg = loaded_cfg if isinstance(loaded_cfg, dict) else {}
            if cfg.get("policy_type") == "neural_net":
                logger.info("[NeuralNetPolicy] loaded from %s", weights_file)
                return cls.from_cfg(cfg, obs_spec, actions=actions)
        hidden = policy_params.get("hidden_sizes", [16, 16])
        logger.info("[NeuralNetPolicy] initialised random weights (hidden=%s)", hidden)
        return cls(obs_spec, action_dim=len(head_names), hidden_sizes=hidden, actions=actions)


# ---------------------------------------------------------------------------
# Observation discretization helper
# ---------------------------------------------------------------------------


def _discretize_obs(obs: np.ndarray, scales: np.ndarray, n_bins: int) -> tuple[int, ...]:
    """
    Map a continuous observation vector to a discrete state key.

    Each feature is divided by its ``ObsSpec`` scale, clipped to [-1, 1] (the
    range the scales describe) and mapped to one of *n_bins* equal-width
    buckets.  Returns a hashable tuple.
    """
    clipped = np.clip(obs / scales, -1.0, 1.0)
    bins = np.minimum((clipped + 1.0) * 0.5 * n_bins, n_bins - 1).astype(np.int32)
    return tuple(bins.tolist())


# ---------------------------------------------------------------------------
# QTablePolicy — shared base for tabular Q-learning policies
# ---------------------------------------------------------------------------


class QTablePolicy(BasePolicy):
    """
    Shared base for tabular Q-learning policies (EpsilonGreedy and UCBQ).

    Manages the Q-table, visit counts, discretization, and Bellman updates.
    Subclasses override _select_action() to implement their exploration strategy.
    """

    def __init__(
        self,
        obs_spec: ObsSpec,
        discrete_actions: np.ndarray,
        alpha: float = 0.1,
        gamma: float = 0.99,
        n_bins: int = DEFAULT_N_BINS,
        max_states: int | None = None,
    ) -> None:
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}")
        self._max_states_param = max_states
        self._max_states = resolve_max_states(max_states, obs_spec.dim, len(discrete_actions))
        logger.info(
            "Q-table: at most %s states (%s; %d features, %d actions)",
            f"{self._max_states:,}",
            "derived from the observation size" if max_states is None else "max_states",
            obs_spec.dim,
            len(discrete_actions),
        )
        if n_bins % 2:
            logger.warning(
                "n_bins=%d is odd: small values of either sign fall in the same middle bin, so the state does not "
                "carry their sign. Use an even n_bins to keep it.",
                n_bins,
            )
        self._evictions = 0
        self._obs_spec = obs_spec
        self._discrete_actions = discrete_actions
        self._n_actions = len(discrete_actions)
        self._alpha = alpha
        self._gamma = gamma
        self._n_bins = n_bins
        self._scales = obs_spec.scales
        self._q_table: dict[tuple, np.ndarray] = {}
        self._n_sa: dict[tuple, np.ndarray] = {}
        self._n_s: dict[tuple, int] = {}
        self._last_obs = None
        self._last_action = None
        self.frozen = False  # True for evaluation: act greedily on Q, learn nothing
        self._eval_steps = 0
        self._eval_unseen = 0  # evaluation steps in states missing from the table

    def _q(self, s: tuple) -> np.ndarray:
        row = self._q_table.get(s)
        if row is None:
            self._evict_to(self._max_states - 1)
            row = self._q_table[s] = np.zeros(self._n_actions, dtype=np.float32)
        return row

    def _evict_to(self, size: int) -> None:
        """Drop least-recently-used states (dict order) from all three tables until len <= size."""
        while len(self._q_table) > size:
            old = next(iter(self._q_table))
            del self._q_table[old]
            self._n_sa.pop(old, None)
            self._n_s.pop(old, None)
            if self._evictions == 0:
                logger.warning(
                    "Q-table reached max_states=%d; evicting least-recently-used states from now on.",
                    self._max_states,
                )
            self._evictions += 1

    def _touch(self, s: tuple) -> None:
        """Mark *s* most-recently-used (move to the end of insertion order)."""
        for table in (self._q_table, self._n_sa, self._n_s):
            if s in table:
                table[s] = table.pop(s)

    def _n(self, s: tuple) -> np.ndarray:
        if s not in self._n_sa:
            self._n_sa[s] = np.zeros(self._n_actions, dtype=np.float32)
        return self._n_sa[s]

    @abstractmethod
    def _select_action(self, state_key: tuple) -> int:
        """Choose an action for state key s.  Implemented by subclasses."""

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s = _discretize_obs(obs, self._scales, self._n_bins)
        self._last_obs = obs
        action_idx = self._greedy_action(s) if self.frozen else self._select_action(s)
        self._last_action = action_idx
        return self._discrete_actions[action_idx].copy()

    def _greedy_action(self, state_key: tuple) -> int:
        """Highest-Q action; 0 for an unseen state.  Does not add the state to the table."""
        row = self._q_table.get(state_key)
        self._eval_steps += 1
        self._eval_unseen += row is None
        return 0 if row is None else int(np.argmax(row))

    def set_evaluation(self) -> str:
        self.frozen = True
        self._eval_steps = self._eval_unseen = 0
        return "greedy on Q (no exploration)"

    @property
    def eval_unseen_counts(self) -> tuple[int, int]:
        """(evaluation steps in states missing from the table, all evaluation steps)."""
        return self._eval_unseen, self._eval_steps

    def update(self, obs: np.ndarray, action, reward: float, next_obs: np.ndarray, done: bool, **kwargs) -> None:
        if self.frozen:
            return
        action_idx = int(action) if np.isscalar(action) else self._nearest_action(action)
        s = _discretize_obs(obs, self._scales, self._n_bins)
        s_ = _discretize_obs(next_obs, self._scales, self._n_bins)
        self._q(s)
        self._touch(s)
        q_next = 0.0 if done else float(np.max(self._q(s_)))
        td = reward + self._gamma * q_next - self._q(s)[action_idx]
        self._q(s)[action_idx] += self._alpha * td
        self._n(s)[action_idx] += 1.0
        self._n_s[s] = self._n_s.get(s, 0) + 1

    def _nearest_action(self, action: np.ndarray) -> int:
        diffs = np.abs(self._discrete_actions - action[np.newaxis, :]).sum(axis=1)
        return int(np.argmin(diffs))

    def on_episode_end(self) -> None:
        self._last_obs = None
        self._last_action = None

    @property
    def n_states_visited(self) -> int:
        return len(self._q_table)

    @property
    def n_evictions(self) -> int:
        return self._evictions

    def save(self, path: str) -> None:
        super().save(path)
        table_path = _qtable_path(path)
        save_qtable_npz(table_path, self._q_table, self._n_sa, self._n_s, self._n_actions, n_bins=self._n_bins)
        logger.info("Q-table saved: %d states → %s", len(self._q_table), table_path)

    def _load_table(self, path: str) -> None:
        check_saved_qtable(path, self._obs_spec, self._n_actions, self._n_bins, self._max_states_param)
        table_path = _qtable_path(path)
        if not os.path.exists(table_path):
            return
        self._q_table, self._n_sa, self._n_s = load_qtable_npz(table_path, self._n_actions)
        if len(self._q_table) > self._max_states:
            logger.warning(
                "Loaded Q-table has %d states but max_states=%d; dropping the %d oldest-saved states.",
                len(self._q_table),
                self._max_states,
                len(self._q_table) - self._max_states,
            )
            self._evict_to(self._max_states)
        logger.info("Q-table loaded: %d states from %s", len(self._q_table), table_path)


# ---------------------------------------------------------------------------
# EpsilonGreedyPolicy
# ---------------------------------------------------------------------------


@register_policy
class EpsilonGreedyPolicy(QTablePolicy):
    """
    Tabular Q-learning with epsilon-greedy exploration.

    Actions are selected from discrete_actions (injected at construction time).
    Q-values are updated online via the Bellman equation after every env step.
    Epsilon decays each episode.
    """

    POLICY_TYPE = "epsilon_greedy"
    LOOP_TYPE = "q_learning"
    bc_clone = False  # set by behaviour cloning, not by a run
    VALID_POLICY_PARAMS: ClassVar[frozenset] = frozenset(
        {"epsilon", "n_bins", "epsilon_decay", "epsilon_min", "alpha", "gamma", "max_states"}
    )

    def __init__(
        self,
        obs_spec: ObsSpec,
        discrete_actions: np.ndarray,
        n_bins: int = DEFAULT_N_BINS,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        alpha: float = 0.1,
        gamma: float = 0.99,
        max_states: int | None = None,
    ) -> None:
        super().__init__(obs_spec, discrete_actions, alpha=alpha, gamma=gamma, n_bins=n_bins, max_states=max_states)
        self._epsilon = epsilon
        self._epsilon_decay = epsilon_decay
        self._epsilon_min = epsilon_min

    def _select_action(self, state_key: tuple) -> int:
        if np.random.random() < self._epsilon:
            return int(np.random.randint(self._n_actions))
        return int(np.argmax(self._q(state_key)))

    def set_evaluation(self) -> str:
        super().set_evaluation()
        return f"greedy (epsilon 0 instead of the saved {self._epsilon:.3f})"

    def on_episode_end(self) -> None:
        super().on_episode_end()
        if self.frozen:
            return
        self._epsilon = max(self._epsilon_min, self._epsilon * self._epsilon_decay)

    def to_cfg(self) -> dict:
        cfg = {
            "policy_type": "epsilon_greedy",
            "n_bins": self._n_bins,
            "epsilon": float(self._epsilon),
            "epsilon_decay": float(self._epsilon_decay),
            "epsilon_min": float(self._epsilon_min),
            "alpha": float(self._alpha),
            "gamma": float(self._gamma),
            "max_states": self._max_states,
            "n_states_visited": self.n_states_visited,
        }
        if self.bc_clone:
            cfg["bc_clone"] = True
        return cfg

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> EpsilonGreedyPolicy:
        epsilon = policy_params.get("epsilon", 1.0)
        if os.path.exists(weights_file) and not re_initialize:
            with open(weights_file) as f:
                _raw = yaml.safe_load(f)
            saved_cfg = _raw if isinstance(_raw, dict) else {}
            if not saved_cfg.get("bc_clone"):  # a clone has explored nothing: the run's epsilon
                saved = float(saved_cfg.get("epsilon", epsilon))
                warn_unmarked_clone(weights_file, "epsilon", saved, 1.0, epsilon)
                epsilon = saved
        policy = cls(
            obs_spec=obs_spec,
            discrete_actions=discrete_actions,
            n_bins=policy_params.get("n_bins", DEFAULT_N_BINS),
            epsilon=epsilon,
            epsilon_decay=policy_params.get("epsilon_decay", 0.995),
            epsilon_min=policy_params.get("epsilon_min", 0.05),
            alpha=policy_params.get("alpha", 0.1),
            gamma=policy_params.get("gamma", 0.99),
            max_states=policy_params.get("max_states"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            policy._load_table(weights_file)
        return policy


# ---------------------------------------------------------------------------
# UCBQPolicy  (UCB1 online Q-learner; formerly mis-named "mcts")
# ---------------------------------------------------------------------------


@register_policy
class UCBQPolicy(QTablePolicy):
    """
    UCB1 online Q-learner (tabular).

    Action selection uses the UCB1 formula:
        score(s, a) = Q(s, a) + c * sqrt(ln(N(s) + 1) / (N(s, a) + 1e-8))

    NOTE: this is NOT Monte-Carlo Tree Search.  It does no env cloning, builds
    no search tree, and runs no rollouts — it incrementally learns Q/count
    tables over real episodes, selecting actions by UCB1.  For model-based tree
    search see the ``alphazero_mcts`` policy.  (Renamed from ``mcts`` to stop
    the name implying AlphaGo/MuZero-style search.)
    """

    POLICY_TYPE = "ucb_q"
    LOOP_TYPE = "q_learning"
    VALID_POLICY_PARAMS: ClassVar[frozenset] = frozenset({"c", "alpha", "gamma", "n_bins", "max_states"})

    def __init__(
        self,
        obs_spec: ObsSpec,
        discrete_actions: np.ndarray,
        c: float = 1.41,
        alpha: float = 0.1,
        gamma: float = 0.99,
        n_bins: int = DEFAULT_N_BINS,
        max_states: int | None = None,
    ) -> None:
        super().__init__(obs_spec, discrete_actions, alpha=alpha, gamma=gamma, n_bins=n_bins, max_states=max_states)
        self._c = c

    def _select_action(self, state_key: tuple) -> int:
        n_s = self._n_s.get(state_key, 0)
        if n_s == 0:
            return int(np.random.randint(self._n_actions))
        ucb = self._q(state_key) + self._c * np.sqrt(math.log(n_s + 1) / (self._n(state_key) + 1e-8))
        return int(np.argmax(ucb))

    def set_evaluation(self) -> str:
        super().set_evaluation()
        return "greedy on Q (no UCB bonus)"

    def on_episode_end(self) -> None:
        pass

    def to_cfg(self) -> dict:
        return {
            "policy_type": "ucb_q",
            "c": float(self._c),
            "alpha": float(self._alpha),
            "gamma": float(self._gamma),
            "n_bins": self._n_bins,
            "max_states": self._max_states,
            "n_states_visited": self.n_states_visited,
        }

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> UCBQPolicy:
        policy = cls(
            obs_spec=obs_spec,
            discrete_actions=discrete_actions,
            c=policy_params.get("c", 1.41),
            alpha=policy_params.get("alpha", 0.1),
            gamma=policy_params.get("gamma", 0.99),
            n_bins=policy_params.get("n_bins", DEFAULT_N_BINS),
            max_states=policy_params.get("max_states"),
        )
        if os.path.exists(weights_file) and not re_initialize:
            policy._load_table(weights_file)
        return policy


# ---------------------------------------------------------------------------
# GeneticPolicy
# ---------------------------------------------------------------------------


@register_policy
class GeneticPolicy(BasePolicy):
    """
    Evolutionary policy: a population of WeightedLinearPolicy instances.

    Each training generation:
      1. Evaluate all population members (one episode each).
      2. Select the top `elite_k` individuals (elites survive unchanged).
      3. Fill the rest via uniform crossover between two random elites + mutation.
      4. Update the champion if any individual beats the previous best.

    Inference always uses the champion (best individual seen so far).
    `save()` writes the champion in WeightedLinearPolicy YAML format.
    """

    POLICY_TYPE = "genetic"
    LOOP_TYPE = "genetic"
    VALID_POLICY_PARAMS: ClassVar[frozenset] = frozenset(
        {"population_size", "elite_k", "mutation_scale", "mutation_share", "eval_episodes", *LINEAR_OUTPUT_KEYS}
    )

    # Class defaults: the TMNF subclass does not pass the output options.
    _bias_term: bool = False
    _proportional_pedals: bool = False
    _actions: np.ndarray | None = None

    @classmethod
    def compatible_with(cls, game_name: str) -> tuple[bool, str | None]:
        return check_continuous_action_compatible(game_name, cls.POLICY_TYPE)

    def __init__(
        self,
        obs_spec: ObsSpec,
        head_names: list[str],
        population_size: int = 10,
        elite_k: int = 3,
        mutation_scale: float = 0.1,
        mutation_share: float = 1.0,
        eval_episodes: int = 1,
        bias_term: bool = False,
        proportional_pedals: bool = False,
        actions: np.ndarray | None = None,
    ) -> None:
        self._obs_spec = obs_spec
        self._actions = actions
        self._head_names = list(head_names) if actions is None else action_head_names(actions)
        self._bias_term = bool(bias_term)
        self._proportional_pedals = bool(proportional_pedals)
        self._pop_size = population_size
        self._elite_k = min(elite_k, population_size)
        self._mutation_scale = mutation_scale
        self._mutation_share = mutation_share
        self._eval_episodes = max(1, int(eval_episodes))
        self._population: list[WeightedLinearPolicy] = []
        self._champion: WeightedLinearPolicy | None = None
        self._champion_reward: float = float("-inf")
        # The stand-in champion of a random start: never scored, never saved.
        self._placeholder: WeightedLinearPolicy | None = None

    def _make_member(self, cfg: dict) -> WeightedLinearPolicy:
        """Factory for population members.  Subclasses can override."""
        return WeightedLinearPolicy.from_cfg(
            cfg,
            self._obs_spec,
            self._head_names,
            bias_term=self._bias_term,
            proportional_pedals=self._proportional_pedals,
            actions=self._actions,
        )

    @property
    def population(self) -> list[WeightedLinearPolicy]:
        return self._population

    @property
    def champion_reward(self) -> float:
        return self._champion_reward

    @property
    def mutation_scale(self) -> float:
        return self._mutation_scale

    @mutation_scale.setter
    def mutation_scale(self, value: float) -> None:
        self._mutation_scale = float(value)

    def initialize_random(self) -> None:
        """Build a fresh random population."""
        rng = np.random.default_rng()
        names = [*self._obs_spec.names, *(["bias"] if self._bias_term else [])]
        pop = []
        for _ in range(self._pop_size):
            cfg = {f"{h}_weights": {n: float(rng.standard_normal()) for n in names} for h in self._head_names}
            pop.append(self._make_member(cfg))
        self._population = pop
        if self._champion is None:
            self._champion = self._placeholder = pop[0]

    def initialize_from_champion(self, champion: WeightedLinearPolicy) -> None:
        """Seed the population by mutating the given champion.

        The champion itself is always included as the first population member so
        that it is re-evaluated on the first generation.  This prevents the
        population drifting away from a known-good solution purely due to
        mutation noise in a stochastic environment.
        """
        self._champion = champion
        self._population = [champion] + [
            champion.mutated(self._mutation_scale, self._mutation_share) for _ in range(self._pop_size - 1)
        ]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        assert self._champion is not None, "GeneticPolicy: champion not set — call initialize_*() first"
        return self._champion(obs)

    def evaluate_and_evolve(self, rewards: list[float]) -> bool:
        """
        Update population based on episode rewards.

        Returns True if the champion was updated this generation.
        """
        assert len(rewards) == len(self._population)
        ranked = sorted(zip(rewards, self._population), key=lambda x: -x[0])
        improved = False

        if ranked[0][0] > self._champion_reward:
            self._champion_reward = ranked[0][0]
            self._champion = ranked[0][1]
            improved = True

        elites = [ind for _, ind in ranked[: self._elite_k]]
        new_pop = list(elites)
        rng_idx = np.random.default_rng()

        while len(new_pop) < self._pop_size:
            i1 = int(rng_idx.integers(self._elite_k))
            i2 = int(rng_idx.integers(self._elite_k))
            child_cfg = self._crossover(elites[i1].to_cfg(), elites[i2].to_cfg())
            child = self._make_member(child_cfg)
            new_pop.append(child.mutated(self._mutation_scale, self._mutation_share))

        self._population = new_pop
        return improved

    @staticmethod
    def _crossover(cfg1: dict, cfg2: dict) -> dict:
        """Uniform weight crossover: each weight is randomly drawn from parent 1 or 2."""
        result: dict = {}
        for key in cfg1:
            if not key.endswith("_weights"):
                continue
            result[key] = {}
            for k in cfg1[key]:
                result[key][k] = cfg1[key][k] if np.random.random() < 0.5 else cfg2[key].get(k, cfg1[key][k])
        return result

    def to_cfg(self) -> dict:
        return {
            "policy_type": "genetic",
            "population_size": self._pop_size,
            "elite_k": self._elite_k,
            "mutation_scale": float(self._mutation_scale),
            "mutation_share": float(self._mutation_share),
            "eval_episodes": self._eval_episodes,
            "champion_reward": float(self._champion_reward),
            "champion_weights": self._champion.to_cfg() if self._champion else {},
        }

    def save(self, path: str) -> None:
        """Save champion in WeightedLinearPolicy YAML format for analytics compatibility."""
        if self._champion is not None:
            self._champion.save(path)

    @classmethod
    def _construct_or_resume(
        cls, *, obs_spec, head_names, discrete_actions, weights_file, policy_params, re_initialize
    ) -> GeneticPolicy:
        pop_size = policy_params.get("population_size", 10)
        elite_k = policy_params.get("elite_k", 3)
        policy = cls(
            obs_spec=obs_spec,
            head_names=head_names,
            population_size=pop_size,
            elite_k=elite_k,
            mutation_scale=policy_params.get("mutation_scale", policy_params.get("_mutation_scale_fallback", 0.1)),
            mutation_share=policy_params.get("mutation_share", policy_params.get("_mutation_share_fallback", 1.0)),
            eval_episodes=policy_params.get("eval_episodes", 1),
            bias_term=policy_params.get("bias_term", False),
            proportional_pedals=policy_params.get("proportional_pedals", False),
            actions=_score_head_actions(discrete_actions, policy_params),
        )
        if os.path.exists(weights_file) and not re_initialize:
            champion = WeightedLinearPolicy(
                obs_spec,
                head_names,
                weights_file,
                bias_term=policy._bias_term,
                proportional_pedals=policy._proportional_pedals,
                actions=policy._actions,
            )
            policy.initialize_from_champion(champion)
            logger.info("[GeneticPolicy] seeded population from champion at %s", weights_file)
        else:
            policy.initialize_random()
            logger.info("[GeneticPolicy] random population of %d", pop_size)
        return policy


# Register the policies defined in other framework modules:
#
# - alphazero_mcts (alphazero.py), pure numpy;
# - cmaes, neural_dqn, reinforce and lstm, each defined at the end of the module
#   holding its algorithm.  Those modules import this one, so when one of them is
#   imported first it is still half-loaded here and registers itself as soon as
#   this import returns;
# - cnn, cnn_discrete (cnn_policy.py), which non-SC2 pixel games need registered
#   at framework load;
# - the SB3 policies (sb3_policies.py); torch stays lazily imported.
from framework import alphazero as _alphazero  # noqa: F401
from framework import cmaes as _cmaes  # noqa: F401
from framework import cnn_policy as _cnn_policy  # noqa: F401
from framework import dqn as _dqn  # noqa: F401
from framework import lstm as _lstm  # noqa: F401
from framework import reinforce as _reinforce  # noqa: F401
from framework import sb3_policies as _sb3_policies  # noqa: F401
