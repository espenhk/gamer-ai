"""StarCraft 2 game adapter — builds config bundles for train_rl."""

from __future__ import annotations

import logging
import math

from framework.policies import register_continuous_action_incompatible
from framework.run_config import GameSpec, ProbeSpec, WarmupSpec
from games.sc2.own_units import sees_hidden_own

logger = logging.getLogger(__name__)

# SC2 uses a multi-head [fn_idx, x, y, queue] action encoding — not the
# continuous steer/accel/brake convention used by the framework's linear and
# genetic policies.  Register so compatible_with() can reject mismatches.
register_continuous_action_incompatible(
    "sc2",
    {
        "hill_climbing": "sc2_genetic",
        "genetic": "sc2_genetic",
        "neural_net": "sc2_neural_net",
        "cmaes": "sc2_cmaes",
        "reinforce": "sc2_reinforce",
        "lstm": "sc2_lstm",
        "neural_dqn": "sc2_neural_dqn",
        "ppo": "sc2_reinforce",
    },
)


def _check_masked_map_actions(map_name: str, policy_type: str, fn_subset, initial_fn_bias=None) -> None:
    """Say so when the action set cannot work on a map that masks attacks (issue #667).

    Only for the policies that take ``fn_subset``.
    """
    from games.sc2.actions import ALL_FUNCTION_NAMES, MOVE_TARGET_FUNCTION_IDS, resolve_fn_subset
    from games.sc2.client import masked_fn_ids

    masked = masked_fn_ids(map_name)
    if policy_type not in ("sc2_genetic", "sc2_cmaes") or not masked:
        return
    ids = set(resolve_fn_subset(fn_subset))
    orders = {i for i in ids - masked if i != 0 and not ALL_FUNCTION_NAMES[i].startswith("select_")}
    if not orders:
        raise ValueError(
            f"fn_subset has no order besides attacks, which are masked on {map_name}; "
            "the policy could only ever idle or select."
        )
    by_name = {name: i for i, name in ALL_FUNCTION_NAMES.items()}
    # Any other type is left to the policy, which says what the key must hold.
    bias_names = initial_fn_bias if isinstance(initial_fn_bias, dict) else {}
    biased = {by_name.get(name, name) for name in bias_names}
    if biased & masked:
        names = ", ".join(ALL_FUNCTION_NAMES[i] for i in sorted(biased & masked))
        raise ValueError(f"initial_fn_bias names actions masked on {map_name}: {names}.")
    if fn_subset not in (None, "all") and ids & masked:
        logger.warning(
            "[SC2Adapter] %s: an attack order does not move the marines onto a shard, so these fn_subset "
            "actions are masked and their weights unused: %s",
            map_name,
            ", ".join(ALL_FUNCTION_NAMES[i] for i in sorted(ids & masked)),
        )
    if map_name == "CollectMineralShards" and not ids & MOVE_TARGET_FUNCTION_IDS.keys():
        logger.warning(
            "[SC2Adapter] %s without move_target_* actions: searches that regress x / y scored below random play "
            "in short runs. See 'Recommended action set per minigame' in games/sc2/README.md.",
            map_name,
        )


#: Policy types that can take ``fn_subset`` or drive the per-unit orders.
_ACTION_SET_POLICIES = ("sc2_genetic", "sc2_cmaes")


def _check_action_set(map_name: str, policy_type: str, training_params: dict, policy_params: dict) -> None:
    """Refuse, before any game starts, an action set the run cannot use (issues #649, #766)."""
    from games.sc2 import per_unit

    is_per_unit = training_params.get("obs_spec_preset") == per_unit.PRESET
    asked = [k for k in ("fn_subset", "initial_fn_bias", "initial_weights") if policy_params.get(k) is not None]
    if is_per_unit:
        asked = [f"obs_spec_preset: {per_unit.PRESET}", *asked]
    if asked and policy_type not in _ACTION_SET_POLICIES:
        raise ValueError(
            f"policy_type {policy_type!r} cannot use {', '.join(asked)}: opt-in action sets and per-unit control "
            f"work with {' and '.join(_ACTION_SET_POLICIES)} only. See 'Which policies can use which action set' "
            "in games/sc2/README.md."
        )
    if not is_per_unit:
        return
    if map_name not in per_unit.MAPS:
        raise ValueError(
            f"obs_spec_preset per_unit gives attack and spacing orders against enemy units; use it on one of "
            f"{', '.join(sorted(per_unit.MAPS))}, not {map_name}."
        )
    unsupported = [k for k in ("enable_belief", "self_play", "max_apm") if training_params.get(k)]
    if unsupported:
        raise ValueError(f"obs_spec_preset per_unit does not support {', '.join(unsupported)}.")


def _check_spread_line(map_name: str, policy_type: str, fn_subset, params) -> None:
    """Reject bad ``spread_line_params``, and ``spread_line`` on a map without enemies."""
    from games.sc2.actions import SPREAD_LINE_FN_IDX, resolve_fn_subset
    from games.sc2.client import _NEUTRAL_TARGET_MAPS
    from games.sc2.spread import SpreadLineParams

    SpreadLineParams.from_config(params)
    # The economy minigames have no enemies either.
    no_enemies = _NEUTRAL_TARGET_MAPS | {"BuildMarines", "CollectMineralsAndGas"}
    if policy_type not in ("sc2_genetic", "sc2_cmaes") or map_name not in no_enemies:
        return
    if SPREAD_LINE_FN_IDX in resolve_fn_subset(fn_subset):
        raise ValueError(f"fn_subset has spread_line, which lines up against enemy units; {map_name} has none.")


# ---------------------------------------------------------------------------
# Picklable env factory (used by framework.parallel_eval for issue #229)
# ---------------------------------------------------------------------------


class _SC2EnvFactory:
    """Zero-arg env factory that survives pickle (closures don't).

    Holds the kwargs needed to call ``games.sc2.env.make_env`` and defers
    the heavy SC2 import until ``__call__`` so importing this adapter
    module doesn't pull in PySC2.
    """

    def __init__(self, **kwargs):
        self._kwargs = kwargs

    def __call__(self):
        from games.sc2.env import make_env

        return make_env(**self._kwargs)

    def for_obs_spec(self, obs_spec) -> _SC2EnvFactory:
        """This factory computing observations by *obs_spec*'s behaviours."""
        return _SC2EnvFactory(**{**self._kwargs, "own_units_on_top": sees_hidden_own(obs_spec)})


def _get_obs_spec(map_name: str, preset: str | None, enable_belief: bool):
    """Return the obs spec for *map_name*, extending with belief dims when requested."""
    from games.sc2.obs_spec import get_spec

    obs_spec = get_spec(map_name, preset=preset)
    if enable_belief:
        from pathlib import Path

        from games.sc2.belief_schema import (
            extend_obs_spec as _extend_belief,
        )
        from games.sc2.belief_schema import (
            load_belief_config,
        )

        _bcfg = load_belief_config(Path(__file__).parent / "config" / "belief_config.yaml")
        obs_spec = _extend_belief(obs_spec, _bcfg)
    return obs_spec


class SC2Adapter:
    name = "sc2"
    config_dir = "games/sc2/config"

    def __init__(self) -> None:
        from games.sc2.bc_adapter import SC2BCAdapter

        self.bc = SC2BCAdapter()

    def _map_name(self, training_params: dict, track_override: str | None) -> str:
        if track_override:
            return track_override
        return training_params.get("map_name", "MoveToBeacon")

    def experiment_dir(
        self,
        experiment_name: str,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        map_name = self._map_name(training_params, track_override)
        policy = training_params.get("policy_type", "sc2_genetic")
        return f"experiments/sc2/{policy}/{map_name}/{experiment_name}"

    def experiment_dir_root(
        self,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        map_name = self._map_name(training_params, track_override)
        policy = training_params.get("policy_type", "sc2_genetic")
        return f"experiments/sc2/{policy}/{map_name}"

    def track_label(
        self,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        map_name = self._map_name(training_params, track_override)
        return f"sc2_{map_name}"

    def decorate_reward_cfg(
        self,
        reward_cfg: dict,
        training_params: dict,
        track_override: str | None,
    ) -> None:
        pass

    def build_game_spec(
        self,
        experiment_name: str,
        experiment_dir: str,
        weights_file: str,
        reward_cfg_file: str,
        training_params: dict,
        track_override: str | None,
    ) -> GameSpec:
        import games.sc2.cnn_policy

        # Side-effect imports register the SC2 policy types in POLICY_REGISTRY
        # so train_rl._make_policy can resolve them.
        import games.sc2.sc2_policies  # noqa: F401 — sc2_genetic/reinforce/cmaes/lstm/neural_net/neural_dqn
        from games.sc2.actions import DISCRETE_ACTIONS
        from games.sc2.analytics import save_experiment_results

        for key in ("fn_subset", "initial_fn_bias"):
            if key in training_params:
                # It would be ignored here (and a list would expand as a grid axis).
                raise ValueError(
                    f"{key} must be set under training_params.policy_params, not at the top level of training_params."
                )
        map_name = self._map_name(training_params, track_override)
        obs_spec_preset = training_params.get("obs_spec_preset")
        enable_belief = training_params.get("enable_belief", False)
        obs_spec = _get_obs_spec(map_name, obs_spec_preset, enable_belief)

        policy_type = training_params.get("policy_type", "sc2_genetic")
        # Spatial obs (dict observation space) is only supported by sc2_cnn.
        # All other SC2 policies operate on flat np.ndarray observations; if
        # the user accidentally left non-empty screen_layers in their config
        # we silently ignore them to avoid crashing those policies.
        # Inject private policy params (skipped by VALID_POLICY_PARAMS validation
        # because keys that start with '_' are excluded from the check).
        # _agent_race is shared by all SC2 policies so their permanent race mask
        # is constructed correctly.  _n_channels is CNN-only.
        pp = training_params.get("policy_params")
        if not isinstance(pp, dict):
            pp = {}
            training_params["policy_params"] = pp
        pp["_agent_race"] = training_params.get("agent_race", "random")
        _check_action_set(map_name, policy_type, training_params, pp)
        _check_masked_map_actions(map_name, policy_type, pp.get("fn_subset"), pp.get("initial_fn_bias"))
        spread_line_params = training_params.get("spread_line_params")
        _check_spread_line(map_name, policy_type, pp.get("fn_subset"), spread_line_params)

        if policy_type == "sc2_cnn":
            screen_layers = training_params.get("screen_layers") or []
            minimap_layers = training_params.get("minimap_layers") or []
            n_channels = len(screen_layers) + len(minimap_layers)
            # Fail fast here (before the SC2 env is launched) on a misconfigured
            # sc2_cnn run with no spatial layers.
            if n_channels == 0:
                raise ValueError(
                    "sc2_cnn requires at least one spatial layer.  Set screen_layers in training_params.yaml."
                )
            pp["_n_channels"] = n_channels
        else:
            screen_layers = []
            minimap_layers = []

        # Use a picklable factory class (not a closure) so the
        # multiprocessing.spawn workers in framework.parallel_eval can
        # reconstruct it after pickling.  Issue #229.
        make_env_fn = _SC2EnvFactory(
            experiment_dir=experiment_dir,
            map_name=map_name,
            max_episode_time_s=training_params["in_game_episode_s"],
            step_mul=training_params.get("step_mul", 1),
            screen_size=training_params.get("screen_size", 64),
            minimap_size=training_params.get("minimap_size", 64),
            agent_race=training_params.get("agent_race", "random"),
            bot_difficulty=training_params.get("bot_difficulty", "very_easy"),
            screen_layers=screen_layers,
            minimap_layers=minimap_layers,
            obs_spec_preset=obs_spec_preset,
            spread_line_params=spread_line_params,
            enable_belief=enable_belief,
            max_apm=training_params.get("max_apm"),
            apm_burst_s=training_params.get("apm_burst_s", 2.0),
            self_play=training_params.get("self_play", False),
            # NOTE: extreme_random_run_count is a *per-client* (per-worker /
            # per-candidate) episode budget, not a global total.  Parallel
            # evaluation spawns one SC2Client per worker, so the aggregate
            # number of random episodes equals this value multiplied by the
            # worker count.  Population-based training (CMA-ES / genetic)
            # creates a fresh client per candidate per generation, meaning
            # each individual's early evaluations are forced random
            # independently.  When deriving the count from n_sims * fraction,
            # account for the active training loop's reset cadence to match
            # the intended exploration budget.
            extreme_random_run_count=(
                max(0, int(training_params["initial_extreme_random_runs"]))
                if training_params.get("initial_extreme_random_runs") is not None
                else max(
                    0,
                    int(
                        math.ceil(
                            max(0, int(training_params.get("n_sims", 0) or 0))
                            * float(training_params.get("initial_extreme_random_fraction", 0.25) or 0.0)
                        )
                    ),
                )
            ),
        )

        return GameSpec(
            experiment_name=experiment_name,
            track=self.track_label(training_params, track_override),
            make_env_fn=make_env_fn,
            obs_spec=obs_spec,
            head_names=["fn_idx", "x", "y", "queue"],
            discrete_actions=DISCRETE_ACTIONS,
            weights_file=weights_file,
            reward_config_file=reward_cfg_file,
            save_results_fn=save_experiment_results,
            game_name=self.name,
            env_factory_for=make_env_fn.for_obs_spec,
        )

    def build_probe(self, training_params: dict) -> ProbeSpec | None:
        return None

    def build_warmup(self, training_params: dict) -> WarmupSpec | None:
        from games.sc2.actions import WARMUP_ACTION

        return WarmupSpec(action=WARMUP_ACTION, steps=1)


def make_adapter() -> SC2Adapter:
    return SC2Adapter()
