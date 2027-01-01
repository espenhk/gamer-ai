"""``--eval`` records what sets the episode length, so ``compare_eval`` can refuse a mismatch (issue #724)."""

from __future__ import annotations

import pytest
import yaml

from framework.compare_eval import CompareError, compare, load_episodes
from framework.evaluate import eval_saved_policy
from framework.game_adapter import GAME_ADAPTERS
from framework.policies import WeightedLinearPolicy
from games.gym_classic.env_specs import resolve_env_spec
from games.gym_classic.obs_spec import build_obs_spec_for
from main import _build_arg_parser


def _eval(directory, out, **params):
    base = {"n_sims": 1, "map_name": "CartPole-v1", "policy_type": "genetic", "in_game_episode_s": 10.0}
    base["policy_params"] = {"population_size": 2, "elite_k": 1}
    (directory / "training_params.yaml").write_text(yaml.safe_dump({**base, **params}))
    args = _build_arg_parser().parse_args(
        [str(directory), "--game", "gym_classic", "--eval", "--num-episodes", "2", "--eval-output", str(out)]
    )
    return eval_saved_policy(GAME_ADAPTERS["gym_classic"](), args)


def test_eval_files_of_different_episode_lengths_are_refused(tmp_path):
    directory = tmp_path / "exp"
    directory.mkdir()
    (directory / "reward_config.yaml").write_text("native_reward_scale: 1.0\n")
    spec = build_obs_spec_for(resolve_env_spec("CartPole-v1"))
    WeightedLinearPolicy(spec, ["action"], str(directory / "policy_weights.yaml"))

    own_limit = _eval(directory, tmp_path / "own.json", use_env_episode_length=True)
    seconds = _eval(directory, tmp_path / "seconds.json")
    capped = _eval(directory, tmp_path / "capped.json", max_episode_steps=60)

    assert own_limit["settings"] == seconds["settings"] == {"track": "CartPole-v1", "max_episode_steps": 500}
    assert capped["settings"]["max_episode_steps"] == 60
    assert compare(load_episodes(tmp_path / "own.json"), load_episodes(tmp_path / "seconds.json"))["same"] == 2
    with pytest.raises(CompareError, match="max_episode_steps: A=500, B=60"):
        compare(load_episodes(tmp_path / "own.json"), load_episodes(tmp_path / "capped.json"))
