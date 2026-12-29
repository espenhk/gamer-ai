"""Tests for games/sc2/benchmark.py and games/sc2/pysc2_compat.py (issue #486).

No SC2 binary or PySC2 install is needed: episodes use fake env/policy objects.
"""

import json

import numpy as np

from games.sc2 import benchmark
from games.sc2.actions import WARMUP_ACTION
from games.sc2.pysc2_compat import _fixed_shuffle


def _result(**overrides):
    r = {
        "map_name": "MoveToBeacon",
        "policy_type": "sc2_genetic",
        "run": "a",
        "training_episodes": 4000,
        "episodes": 100,
        "mean": 20.0,
        "std": 2.0,
        "min": 15.0,
        "max": 25.0,
    }
    r.update(overrides)
    return r


def test_fixed_shuffle_matches_pre_311_shuffle_with_half():
    items = list(range(6))
    _fixed_shuffle(items)
    # Fisher-Yates with j = int(0.5 * (i + 1)): swaps (5,3) (4,2) (3,2) (2,1) (1,1).
    assert items == [0, 5, 1, 4, 2, 3]


def test_references_cite_a_source_for_every_score():
    sources = benchmark.load_references()
    for s in sources.values():
        assert s["url"].startswith("https://")
        assert s["metric"]
    assert sources["reaver_a2c"]["scores"]["MoveToBeacon"] == 26.3
    assert sources["reaver_a2c"]["scores"]["CollectMineralShards"] == 102.8


def test_summarise():
    assert benchmark.summarise([1.0, 3.0]) == {"episodes": 2, "mean": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}


def test_training_episodes_counts_recorded_generations(tmp_path):
    params = {"population_size": 20, "eval_episodes": 2, "n_sims": 100}
    assert benchmark.training_episodes(tmp_path, params) is None
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "experiment_data.json").write_text(json.dumps({"greedy_sims": [{}, {}, {}]}))
    assert benchmark.training_episodes(tmp_path, params) == 3 * 20 * 2
    # The long-run harness's cross-chunk count wins over the last chunk's data.
    (tmp_path / "run_progress.json").write_text(json.dumps({"iterations_done": 50}))
    assert benchmark.training_episodes(tmp_path, params) == 50 * 20 * 2


def test_report_picks_best_run_per_map_and_policy():
    results = [_result(run="low", mean=5.0), _result(run="high", mean=21.0), _result(policy_type="sc2_cmaes")]
    table = benchmark.format_report(results, benchmark.load_references())
    assert "high (of 2)" in table
    assert "low" not in table
    assert "a (of 1)" in table
    assert "26.3" in table
    assert "full budget" in table


def test_report_flags_preliminary_results():
    assert not benchmark.is_preliminary(_result())
    assert benchmark.is_preliminary(_result(training_episodes=80))
    assert benchmark.is_preliminary(_result(training_episodes=None))
    assert benchmark.is_preliminary(_result(episodes=20))


def test_collect_results_reads_each_file_once(tmp_path):
    run = tmp_path / "grid" / "combo" / "results"
    run.mkdir(parents=True)
    (run / benchmark.SCORE_FILE).write_text(json.dumps(_result()))
    assert len(benchmark.collect_results([str(tmp_path), str(tmp_path / "grid")])) == 1


class _Env:
    def __init__(self):
        self.actions = []

    def reset(self):
        return np.zeros(1), {}

    def step(self, action):
        self.actions.append(action)
        done = len(self.actions) == 3
        return np.zeros(1), 0.0, done, False, {"score": float(len(self.actions))}


class _Policy:
    def __init__(self):
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        return np.zeros(4)

    def on_episode_start(self, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass


def test_play_episode_warms_up_then_returns_final_score():
    env, policy = _Env(), _Policy()
    assert benchmark.play_episode(env, policy) == 3.0
    np.testing.assert_array_equal(env.actions[0], WARMUP_ACTION)
    assert policy.calls == 2


def test_cmaes_policy_provides_a_parallel_eval_template():
    """Without it, ``n_workers > 1`` raised "Cannot select template policy"."""
    from framework.training import _select_template_policy
    from games.sc2.sc2_policies import SC2CMAESPolicy

    policy = SC2CMAESPolicy(population_size=4)
    template = _select_template_policy(policy)
    flat = np.arange(len(template.to_flat()), dtype=np.float32)
    np.testing.assert_array_equal(template.with_flat(flat).to_flat(), flat)
