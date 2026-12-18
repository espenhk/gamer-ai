"""Gymnasium MuJoCo game adapter — builds config bundles for train_rl."""

from __future__ import annotations

from framework.gym_support import GymActionCodec
from framework.run_config import GameSpec, ProbeSpec, WarmupSpec
from games.gym_mujoco import policies as _policies  # noqa: F401 — registers the policy-compatibility gate at import
from games.gym_mujoco.env_specs import DEFAULT_MAP_NAME, resolve_env_spec


def _sanitize(name: str) -> str:
    """Make *name* safe for use as a directory component."""
    return name.replace("/", "_").replace(" ", "_")


class GymMujocoAdapter:
    name = "gym_mujoco"
    config_dir = "games/gym_mujoco/config"

    def experiment_dir(
        self,
        experiment_name: str,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        policy = training_params.get("policy_type", "hill_climbing")
        track = self.track_label(training_params, track_override)
        return f"experiments/gym_mujoco/{policy}/{track}/{experiment_name}"

    def experiment_dir_root(
        self,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        policy = training_params.get("policy_type", "hill_climbing")
        track = self.track_label(training_params, track_override)
        return f"experiments/gym_mujoco/{policy}/{track}"

    def track_label(
        self,
        training_params: dict,
        track_override: str | None,
    ) -> str:
        return _sanitize(track_override or training_params.get("map_name", DEFAULT_MAP_NAME))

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
        from games.gym_mujoco.analytics import save_experiment_results
        from games.gym_mujoco.env import check_dependencies, make_env
        from games.gym_mujoco.obs_spec import build_obs_spec_for
        from games.gym_mujoco.policies import ensure_policies_registered

        ensure_policies_registered()

        map_name = track_override or training_params.get("map_name", DEFAULT_MAP_NAME)
        env_spec = resolve_env_spec(map_name)  # ValueError for unsupported ids, before any env is built
        check_dependencies(env_spec, map_name)  # ImportError with an install hint when mujoco is missing

        codec = GymActionCodec(
            env_spec.action_space,
            head_names=list(env_spec.action_names),
            n_levels=training_params.get("discrete_levels"),
        )
        max_episode_steps = training_params.get("max_episode_steps")
        # The master config sets use_env_episode_length: true so every env runs at Gymnasium's own
        # 1000-step limit (comparable with published returns).  in_game_episode_s stays in the master
        # only because the framework requires it; it sets the step cap when the flag is false or absent.
        episode_s = training_params.get("in_game_episode_s")
        if training_params.get("use_env_episode_length", False):
            episode_s = None
        render_mode = training_params.get("render_mode")

        def _make_env():
            return make_env(
                experiment_dir=experiment_dir,
                map_name=map_name,
                max_episode_time_s=episode_s,
                max_episode_steps=int(max_episode_steps) if max_episode_steps else None,
                discrete_levels=training_params.get("discrete_levels"),
                render_mode=render_mode,
            )

        return GameSpec(
            experiment_name=experiment_name,
            track=self.track_label(training_params, track_override),
            make_env_fn=_make_env,
            obs_spec=build_obs_spec_for(env_spec),
            head_names=codec.head_names,
            discrete_actions=codec.discrete_actions,
            weights_file=weights_file,
            reward_config_file=reward_cfg_file,
            save_results_fn=save_experiment_results,
            game_name=self.name,
        )

    def build_probe(self, training_params: dict) -> ProbeSpec | None:
        return None

    def build_warmup(self, training_params: dict) -> WarmupSpec | None:
        return None


def make_adapter() -> GymMujocoAdapter:
    return GymMujocoAdapter()
