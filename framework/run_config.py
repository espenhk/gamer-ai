"""Config bundles consumed by train_rl.

Each dataclass groups related settings so the training loop signature stays
small.  Game adapters build a GameSpec once per experiment; RunConfig carries
algorithm-level knobs that apply to every game.  The optional ProbeSpec and
WarmupSpec handle TMNF-specific probe/cold-start and warmup phases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Game / track binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarmStart:
    """Weights a run starts from that are not yet in its experiment folder (a grid's BC warm start)."""

    weights_file: str  # the policy is built from this file (and its siblings)
    # Copies them into the folder; train_rl calls it with before_first_write, after
    # moving a policy that re_initialize replaces into discarded/.
    install: Callable[[], None]


@dataclass(frozen=True)
class GameSpec:
    """Game/track-specific binding, built once per experiment by the adapter."""

    experiment_name: str
    track: str  # label used in results/dir naming
    make_env_fn: Callable[[], Any]  # factory returning a BaseGameEnv
    obs_spec: Any  # ObsSpec instance
    head_names: list[str]  # e.g. ["steer","accel","brake"]
    discrete_actions: Any  # np.ndarray
    weights_file: str
    reward_config_file: str
    game_name: str  # adapter.name; used for policy/game compatibility checks
    save_results_fn: Callable | None = None  # optional callable(data, results_dir)
    # Set by a game whose observation/action encoding changed incompatibly: saved
    # weights that do not carry the same tag are refused (framework/obs_fingerprint.py).
    io_encoding: str | None = None
    # Former scales (name -> scale) of features whose scale the game changed: a saved policy
    # is loaded with the scales it was trained with, and these when it has no record of them.
    former_obs_scales: dict[str, float] | None = None
    # Set by a game whose env computes observations by obs_spec.behaviours: the env factory
    # for a spec with other behaviours than obs_spec's (a saved policy keeps its own).
    # make_env_fn is used when the behaviours are the same.
    env_factory_for: Callable[[Any], Callable[[], Any]] | None = None
    # Called once by train_rl, when everything that can refuse the run has passed and before
    # it writes the first policy (main.py writes a decorated reward_config.yaml here).
    before_first_write: Callable[[], None] | None = None
    warm_start: WarmStart | None = None


# ---------------------------------------------------------------------------
# Algorithm-level config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """Algorithm-level config that applies to all games."""

    n_sims: int
    in_game_episode_s: float
    speed: float = 1.0
    mutation_scale: float = 0.05
    mutation_share: float = 1.0
    adaptive_mutation: bool = True
    patience: int = 0
    policy_type: str = "hill_climbing"
    policy_params: dict = field(default_factory=dict)
    training_params: dict = field(default_factory=dict)  # raw YAML for record-keeping

    @classmethod
    def from_training_params(cls, p: dict) -> RunConfig:
        """Build a RunConfig from a training-params dict with safe defaults."""
        return cls(
            n_sims=p["n_sims"],
            in_game_episode_s=p["in_game_episode_s"],
            speed=p.get("speed", 1.0),
            mutation_scale=p.get("mutation_scale", 0.05),
            mutation_share=p.get("mutation_share", 1.0),
            adaptive_mutation=p.get("adaptive_mutation", True),
            patience=p.get("patience", 0),
            policy_type=p.get("policy_type", "hill_climbing"),
            policy_params=p.get("policy_params", {}),
            training_params=p,
        )


# ---------------------------------------------------------------------------
# Probe action
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeAction:
    """A single fixed-action probe episode: action vector + human-readable name."""

    action: Any  # np.ndarray — action to hold constant for the whole episode
    name: str  # short description, e.g. "accel" or "brake left"


# ---------------------------------------------------------------------------
# TMNF-only optional specs (pass None to skip)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeSpec:
    """Probe + cold-start phase config."""

    actions: list[ProbeAction]
    probe_in_game_s: float
    cold_start_restarts: int
    cold_start_sims: int


@dataclass(frozen=True)
class WarmupSpec:
    """Forced-action warmup at episode start."""

    action: Any  # np.ndarray
    steps: int
