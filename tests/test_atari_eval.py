"""``main.py <experiment> --game atari --eval`` on real ALE games (issue #680).

Needs ``ale-py``; the SB3 cases also need ``stable-baselines3`` and
``sb3-contrib``.  CI runs the file in ``test-atari`` (SB3 cases skip) and in
``test-sb3`` (all cases).  The window ``--eval`` opens is switched off here.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_readme_policies import _ROOT

import games.atari.adapter as atari_adapter
import games.atari.env as atari_env
from framework.compare_eval import compare, load_episodes
from framework.evaluate import HELD_OUT_SEED_BASE, check_training_seed, held_out_seeds
from framework.run_config import RunConfig
from framework.training import train_rl
from games.atari.adapter import AtariAdapter
from games.atari.eval import eval_atari
from games.atari.obs_spec import ATARI_OBS_SPEC
from main import _build_arg_parser

# At import time, before test_atari_env.py can put its stub in sys.modules.
try:
    import ale_py  # noqa: F401

    _HAS_ALE = True
except ImportError:
    _HAS_ALE = False

pytestmark = pytest.mark.skipif(not _HAS_ALE, reason="ale-py is not installed")

_EPISODE_STEPS = 60
_SB3_PARAMS = {
    "ppo": {"n_steps": 32, "batch_size": 16, "hidden_sizes": [8]},
    "qr_dqn": {"buffer_size": 200, "learning_starts": 20, "hidden_sizes": [8]},
}


@pytest.fixture(autouse=True)
def _no_window(monkeypatch):
    monkeypatch.setattr(AtariAdapter, "config_dir", str(_ROOT / "games/atari/config"))
    real_make_env = atari_adapter.make_env

    def _make_env(**kwargs):
        return real_make_env(**{**kwargs, "render_mode": None})

    monkeypatch.setattr(atari_adapter, "make_env", _make_env)


def _experiment(tmp_path: Path, policy_type: str, policy_params: dict) -> Path:
    path = tmp_path / "run"
    path.mkdir()
    params = {
        "map_name": "Breakout-v5",
        "in_game_episode_s": _EPISODE_STEPS / 60,
        "n_sims": 1,
        "policy_type": policy_type,
        "policy_params": policy_params,
    }
    (path / "training_params.yaml").write_text(yaml.safe_dump(params))
    (path / "reward_config.yaml").write_text((_ROOT / "games/atari/config/reward_config.yaml").read_text())
    return path


def _train(path: Path) -> None:
    """Train in the adapter's own env for the experiment's ``map_name``, as ``main.py`` does."""
    params = yaml.safe_load((path / "training_params.yaml").read_text())
    spec = AtariAdapter().build_game_spec(
        path.name,
        str(path),
        str(path / "policy_weights.yaml"),
        str(path / "reward_config.yaml"),
        params,
        None,
    )
    train_rl(
        dataclasses.replace(spec, save_results_fn=None),
        RunConfig.from_training_params(params),
        no_interrupt=True,
    )


def _eval(path: Path, *extra: str, episodes: int = 2) -> dict | None:
    argv = [str(path), "--game", "atari", "--eval", "--num-episodes", str(episodes), *extra]
    return eval_atari(str(path), _build_arg_parser().parse_args(argv))


def _tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("policy_type", ["ppo", "qr_dqn"])
def test_sb3_final_and_best_models_are_evaluated(policy_type, tmp_path):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    from framework.policies import POLICY_REGISTRY
    from framework.sb3_policies import _SB3Policy
    from framework.sb3_support import NormalizeObsWrapper

    extra = _SB3_PARAMS[policy_type]
    path = _experiment(tmp_path, policy_type, {"total_timesteps": 200, "seed": 0, **extra})
    _train(path)
    before = _tree(path)

    results = {model: _eval(path, "--eval-model", model) for model in ("final", "best")}
    for model, result in results.items():
        assert (result["model"], result["policy_type"]) == (model, policy_type)
        assert result["num_timesteps"] > 0
        assert result["action_selection"].startswith("deterministic")
        assert result["settings"] == {"track": "Breakout-v5", "max_episode_steps": _EPISODE_STEPS}
        assert [r["seed"] for r in result["episodes"]] == held_out_seeds(2)
        assert result["summary"]["standard_score"]["mean"] == result["summary"]["native_return"]["mean"]
        assert (path / "results" / f"eval_{model}.json").is_file()

    # The default is the final model, and a second run repeats the file exactly.
    first = (path / "results" / "eval_final.json").read_bytes()
    _eval(path)
    assert (path / "results" / "eval_final.json").read_bytes() == first
    # Nothing but the results files was written or changed: no learning.
    after = _tree(path)
    assert {k: v for k, v in after.items() if not k.startswith("results/eval_")} == before

    # Independent of the evaluation code: the saved model, greedy, on normalised observations.
    cls = POLICY_REGISTRY[policy_type]
    assert issubclass(cls, _SB3Policy)
    model = cls._resolve_algo().load(results["final"]["model_file"], device="cpu")
    env = NormalizeObsWrapper(
        atari_env.make_env(
            experiment_dir=path,
            map_name="Breakout-v5",
            max_episode_time_s=_EPISODE_STEPS / 60,
            row_actions=policy_type == "qr_dqn",
        ),
        ATARI_OBS_SPEC.scales,
    )
    try:
        for row in results["final"]["episodes"]:
            obs, _ = env.reset(seed=row["seed"])
            total, steps, done = 0.0, 0, False
            while not done:
                action, _state = model.predict(obs, deterministic=True)
                if policy_type == "qr_dqn":
                    action = np.array([float(action)])
                obs, _reward, terminated, truncated, info = env.step(action)
                total += info["native_reward"]
                steps += 1
                done = terminated or truncated
            assert (row["native_return"], row["steps"]) == (total, steps)
    finally:
        env.close()

    # compare_eval pairs the two files by seed.
    sides = [load_episodes(path / "results" / f"eval_{m}.json") for m in ("final", "best")]
    assert compare(*sides)["episodes"] == 2


@pytest.mark.parametrize("model", [None, "best"])
def test_sb3_eval_without_a_model_is_refused(model, tmp_path):
    pytest.importorskip("stable_baselines3")
    path = _experiment(tmp_path, "ppo", {})
    before = _tree(path)
    with pytest.raises(SystemExit, match=f"No {model or 'final'} model at"):
        _eval(path, *(["--eval-model", model] if model else []))
    assert _tree(path) == before


@pytest.mark.parametrize(
    ("policy_type", "policy_params"),
    [("genetic", {"population_size": 2, "elite_k": 1}), ("lstm", {"population_size": 2, "hidden_size": 4})],
)
def test_champion_writes_a_results_file(policy_type, policy_params, tmp_path, capsys):
    path = _experiment(tmp_path, policy_type, policy_params)
    _train(path)
    # A shaped reward that differs from the game score in every episode.
    (path / "reward_config.yaml").write_text("native_reward_scale: 0.5\nstep_penalty: -0.01\n")
    before = _tree(path)
    output = tmp_path / "out.json"
    first = _eval(path, "--eval-output", str(output))
    printed = capsys.readouterr().out
    for i, row in enumerate(first["episodes"], 1):
        assert row["native_return"] != row["reward"]
        assert f"Episode {i}/2  score={row['native_return']:.1f}  " in printed
    mean = np.mean([row["native_return"] for row in first["episodes"]])
    assert f"Score    : mean={mean:.1f}  " in printed
    assert json.loads(output.read_text()) == first
    assert _eval(path, "--eval-output", str(output)) == first
    assert (first["model"], first["settings"]["max_episode_steps"]) == ("champion", _EPISODE_STEPS)
    assert _tree(path) == before
    with pytest.raises(SystemExit, match="does not apply"):
        _eval(path, "--eval-model", "final")


def test_reinforce_evaluation_repeats_itself(tmp_path, monkeypatch):
    path = _experiment(tmp_path, "reinforce", {"hidden_sizes": [4]})
    _train(path)
    sent: list[int] = []  # bounded by the two short evaluations
    real_step = atari_env.AtariEnv.step

    def _recording_step(env, action):
        sent.append(int(action[0]))
        return real_step(env, action)

    monkeypatch.setattr(atari_env.AtariEnv, "step", _recording_step)
    first = _eval(path)
    first_actions = sent.copy()
    sent.clear()
    assert _eval(path) == first
    assert sent == first_actions
    assert len(set(sent)) > 1  # still sampled, not greedy


def test_eval_of_a_run_trained_on_a_held_out_seed_is_refused(tmp_path):
    path = _experiment(tmp_path, "genetic", {"seed": HELD_OUT_SEED_BASE + 5})
    (path / "policy_weights.yaml").write_text("{}\n")
    before = _tree(path)
    with pytest.raises(SystemExit, match="reserved for held-out evaluation"):
        _eval(path)
    assert _tree(path) == before


def test_model_choice_is_refused_for_a_q_table(tmp_path):
    path = _experiment(tmp_path, "epsilon_greedy", {})
    (path / "policy_weights.yaml").write_text("{}\n")
    with pytest.raises(SystemExit, match="does not apply"):
        _eval(path, "--eval-model", "best")


def test_training_may_not_use_a_held_out_seed():
    with pytest.raises(ValueError, match="held-out"):
        check_training_seed("atari", {"seed": HELD_OUT_SEED_BASE})
