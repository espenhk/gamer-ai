"""ViZDoom game adapter — builds config bundles for train_rl."""

from __future__ import annotations

from framework.cnn_policy import register_pixel_obs_game
from framework.run_config import GameSpec, ProbeSpec, WarmupSpec
from games.vizdoom.actions import build_discrete_actions
from games.vizdoom.analytics import save_experiment_results
from games.vizdoom.env import DEFAULT_SCENARIO, make_env, scenario_info
from games.vizdoom.obs_spec import build_obs_spec

register_pixel_obs_game("vizdoom")

#: Policies that consume the ``{"flat", "spatial"}`` dict observation.  Every
#: other framework policy expects a flat vector and would crash on step one.
SUPPORTED_POLICIES = ("cnn_discrete",)


def _sanitize(name: str) -> str:
    """Make *name* safe for use as a directory component."""
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_")


class VizDoomAdapter:
    name = "vizdoom"
    config_dir = "games/vizdoom/config"

    def experiment_dir(self, experiment_name: str, training_params: dict, track_override: str | None) -> str:
        policy = training_params.get("policy_type", "cnn_discrete")
        track = self.track_label(training_params, track_override)
        return f"experiments/vizdoom/{policy}/{track}/{experiment_name}"

    def experiment_dir_root(self, training_params: dict, track_override: str | None) -> str:
        policy = training_params.get("policy_type", "cnn_discrete")
        track = self.track_label(training_params, track_override)
        return f"experiments/vizdoom/{policy}/{track}"

    def track_label(self, training_params: dict, track_override: str | None) -> str:
        raw = track_override or training_params.get("map_name", DEFAULT_SCENARIO)
        return _sanitize(str(raw))

    def decorate_reward_cfg(self, reward_cfg: dict, training_params: dict, track_override: str | None) -> None:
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
        policy_type = training_params.get("policy_type", "cnn_discrete")
        if policy_type not in SUPPORTED_POLICIES:
            raise ValueError(
                f"policy_type={policy_type!r} is not supported for game 'vizdoom': observations are "
                f"{{'flat', 'spatial'}} pixel dicts.  Use one of {list(SUPPORTED_POLICIES)}."
            )

        scenario = track_override or training_params.get("map_name", DEFAULT_SCENARIO)
        frame_skip = int(training_params.get("frame_skip", 4))
        frame_width = int(training_params.get("frame_width", 64))
        frame_height = int(training_params.get("frame_height", 48))
        frame_stack = int(training_params.get("frame_stack", 4))
        action_mode = training_params.get("action_mode", "combinations")

        buttons, variables = scenario_info(scenario)
        discrete_actions = build_discrete_actions(len(buttons), action_mode)
        obs_spec = build_obs_spec(variables)

        # Private param injected for the CNN policy (skipped by VALID_POLICY_PARAMS validation).
        pp = training_params.get("policy_params")
        if not isinstance(pp, dict):
            pp = {}
            training_params["policy_params"] = pp
        pp["_n_channels"] = frame_stack

        def _make_env():
            return make_env(
                experiment_dir=experiment_dir,
                scenario=scenario,
                max_episode_time_s=training_params["in_game_episode_s"],
                frame_skip=frame_skip,
                frame_width=frame_width,
                frame_height=frame_height,
                frame_stack=frame_stack,
                action_mode=action_mode,
            )

        return GameSpec(
            experiment_name=experiment_name,
            track=self.track_label(training_params, track_override),
            make_env_fn=_make_env,
            obs_spec=obs_spec,
            head_names=["action"],
            discrete_actions=discrete_actions,
            weights_file=weights_file,
            reward_config_file=reward_cfg_file,
            save_results_fn=save_experiment_results,
            game_name=self.name,
        )

    def build_probe(self, training_params: dict) -> ProbeSpec | None:
        return None

    def build_warmup(self, training_params: dict) -> WarmupSpec | None:
        return None


def make_adapter() -> VizDoomAdapter:
    return VizDoomAdapter()
