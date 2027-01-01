"""Tests for games/sc2/benchmark.py and games/sc2/pysc2_compat.py (issue #486).

No SC2 binary or PySC2 install is needed: episodes use fake env/policy objects.
"""

import hashlib
import json

import numpy as np
import pytest
import yaml

from framework.compare_eval import compare, load_episodes
from games.sc2 import benchmark
from games.sc2.actions import WARMUP_ACTION
from games.sc2.obs_spec import get_spec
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
    assert ">= 2,000 training episodes" in table


def test_report_marks_old_scores_of_exploring_policies():
    def table(**extra):
        result = {"map_name": "MoveToBeacon", "policy_type": "sc2_neural_dqn", "run": "r", "mean": 5.0}
        result |= {"std": 0.0, "min": 5, "max": 5, "episodes": 100, **extra}
        return benchmark.format_report([result], benchmark.load_references())

    assert "not scored greedily" in table()
    assert "not scored greedily" not in table(action_selection="greedy")
    assert "not scored greedily" not in table(policy_type="sc2_genetic")


def test_report_flags_preliminary_results():
    assert not benchmark.is_preliminary(_result())
    assert benchmark.is_preliminary(_result(training_episodes=80))
    assert benchmark.is_preliminary(_result(training_episodes=None))
    assert benchmark.is_preliminary(_result(episodes=20))


def test_status_reports_configured_budget_and_random_floor():
    sources = benchmark.load_references()
    assert benchmark.configured_episodes({"n_sims": 500, "population_size": 40, "eval_episodes": 2}) == 40_000
    partial = benchmark.status(_result(training_episodes=2000, configured_episodes=40_000), sources)
    assert "partial budget (2,000 of 40,000 episodes)" in partial
    assert "random" not in partial
    done = _result(training_episodes=40_000, configured_episodes=40_000, mean=0.5)
    assert "configured budget" in benchmark.status(done, sources)
    assert "at or below random" in benchmark.status(done, sources)


def test_score_continues_past_a_failing_directory(monkeypatch):
    seen = []

    def fake(experiment_dir, episodes, model):
        seen.append(experiment_dir)
        if experiment_dir == "bad":
            raise SystemExit("No champion weights")

    monkeypatch.setattr(benchmark, "score_experiment", fake)
    with pytest.raises(SystemExit, match="1 of 3 not scored: bad"):
        benchmark.main(["score", "a", "bad", "b"])
    assert seen == ["a", "bad", "b"]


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
        self.start_info = None

    def __call__(self, obs):
        self.calls += 1
        return np.zeros(4)

    def on_episode_start(self, **kwargs):
        self.start_info = kwargs["info"]

    def update(self, *args, **kwargs):
        pass


def test_play_episode_warms_up_then_returns_final_score():
    env, policy = _Env(), _Policy()
    assert benchmark.play_episode(env, policy) == 3.0
    np.testing.assert_array_equal(env.actions[0], WARMUP_ACTION)
    assert policy.calls == 2
    # #593: the policy starts on the info of the warm-up step, not of reset().
    assert policy.start_info == {"score": 1.0}


def test_cmaes_policy_provides_a_parallel_eval_template():
    """Without it, ``n_workers > 1`` raised "Cannot select template policy"."""
    from framework.training import _select_template_policy
    from games.sc2.sc2_policies import SC2CMAESPolicy

    policy = SC2CMAESPolicy(population_size=4)
    template = _select_template_policy(policy)
    flat = np.arange(len(template.to_flat()), dtype=np.float32)
    np.testing.assert_array_equal(template.with_flat(flat).to_flat(), flat)


# ---------------------------------------------------------------------------
# score --seeds (issue #724): the real SC2Env around a fake client
# ---------------------------------------------------------------------------


class _FakeClient:
    """Stands in for SC2Client: a seeded game depends on its seed and the actions only."""

    made: list = []

    def __init__(self, *args, **kwargs):
        self.seeded: list[tuple[int, int]] = []
        self.closed = False
        self._pending: int | None = None
        self._unseeded = 0
        self._dim = get_spec("MoveToBeacon", preset="minigame").dim
        _FakeClient.made.append(self)

    def check_episode_seed_support(self):
        pass

    def set_episode_seed(self, seed, episode=0):
        self.seeded.append((seed, episode))
        self._pending = seed

    def reset(self):
        if self._pending is None:  # no seed set: a different game every time
            self._unseeded += 1
            seed = 900_000 + self._unseeded
        else:
            seed, self._pending = self._pending, None
        self._game = np.random.default_rng(seed)
        self._length = 3 + seed % 4
        self._steps, self._score = 0, 0.0
        return self._obs(), self._info()

    def step(self, action):
        self._steps += 1
        self._score += float(int(self._game.integers(0, 10)) + round(float(np.sum(action[1:3])), 3))
        return self._obs(), self._score, self._steps >= self._length, self._info()

    def close(self):
        self.closed = True

    def _obs(self):
        return self._game.random(self._dim).astype(np.float32) * 10

    def _info(self):
        return {"score": self._score, "available_fn_ids": [0, 1, 2, 3], "game_loop": 8.0 * self._steps}


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """An experiment directory with a ``sc2_genetic`` champion, scored on :class:`_FakeClient`."""
    from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

    _FakeClient.made = []
    monkeypatch.setattr("games.sc2.env.SC2Client", _FakeClient)
    directory = tmp_path / "run"
    directory.mkdir()
    params = {"map_name": "MoveToBeacon", "obs_spec_preset": "minigame", "policy_type": "sc2_genetic"}
    (directory / "training_params.yaml").write_text(yaml.safe_dump(params))
    np.random.seed(0)
    SC2MultiHeadLinearPolicy(get_spec("MoveToBeacon", preset="minigame")).save(str(directory / "policy_weights.yaml"))
    return directory


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _score(experiment, out, *extra):
    benchmark.main(["score", str(experiment), "--seeds", "4", "--out", str(out), *extra])
    return _rows(out)


def test_seeded_rows_carry_the_seed_the_policy_and_the_settings(experiment, tmp_path):
    rows = _score(experiment, tmp_path / "a.jsonl")

    # The seed has to reach the env: fails if set_episode_seed is not called.
    assert _FakeClient.made[-1].seeded == [(100_000 + i, 0) for i in range(4)]
    assert _FakeClient.made[-1].closed
    assert [r["seed"] for r in rows] == [100_000, 100_001, 100_002, 100_003]
    weights = (experiment / "policy_weights.yaml").read_bytes()
    for r in rows:
        assert r["policy_sha256"] == hashlib.sha256(weights).hexdigest()
        assert r["game"] == "sc2" and r["map_name"] == "MoveToBeacon" and r["model"] == "final"
        assert r["code_version"] and r["run"] == "run" and len(r["action_hash"]) == 16
        assert r["settings"]["episode_seeding"] == 2
        assert r["settings"]["step_mul"] == 8 and r["settings"]["max_episode_time_s"] == 600.0
        assert r["settings"]["obs_spec_preset"] == "minigame" and 2 in r["settings"]["fn_subset"]
    # _FakeClient: 3 + seed % 4 game steps, the warm-up included.
    assert [r["steps"] for r in rows] == [3 + r["seed"] % 4 for r in rows]
    assert not (tmp_path / "a.jsonl.partial").exists()
    assert not (experiment / "results" / benchmark.SCORE_FILE).exists()


def test_seeded_episodes_repeat_across_runs_and_differ_across_seeds(experiment, tmp_path):
    first = _score(experiment, tmp_path / "a.jsonl", "--verify", "2")
    assert _FakeClient.made[-1].seeded[4:] == [(100_000, 0), (100_001, 0)]
    second = _score(experiment, tmp_path / "b.jsonl")

    assert first == second
    assert len({r["score"] for r in first}) > 1 and len({r["action_hash"] for r in first}) > 1
    shifted = _score(experiment, tmp_path / "c.jsonl", "--seed-start", "7")
    assert [r["seed"] for r in shifted] == [7, 8, 9, 10]

    result = compare(load_episodes(tmp_path / "a.jsonl"), load_episodes(tmp_path / "b.jsonl"))
    assert (result["same"], result["difference_b_minus_a"]) == (4, 0.0)


def test_seeded_scoring_never_overwrites(experiment, tmp_path):
    out = tmp_path / "a.jsonl"
    out.write_text("keep me")
    with pytest.raises(SystemExit, match="exists"):
        _score(experiment, out)
    assert out.read_text() == "keep me"

    partial = tmp_path / "b.jsonl.partial"
    partial.write_text("half a run")
    with pytest.raises(SystemExit, match="exists"):
        _score(experiment, tmp_path / "b.jsonl")
    assert partial.read_text() == "half a run" and not (tmp_path / "b.jsonl").exists()


def test_verify_fails_on_a_policy_that_does_not_replay(experiment, tmp_path, monkeypatch):
    class _Drifting(_Policy):
        def __call__(self, obs):
            self.calls += 1  # never reset: the same seed plays other actions later
            return np.array([2.0, self.calls / 100, 0.0, 0.0])

    monkeypatch.setattr(benchmark, "_load_champion", lambda *args, **kwargs: _Drifting())
    out = tmp_path / "a.jsonl"
    with pytest.raises(SystemExit, match="seed 100000: score .* action_hash"):
        _score(experiment, out, "--verify", "1")
    assert not out.exists()
    assert len(_rows(tmp_path / "a.jsonl.partial")) == 4
    assert _FakeClient.made[-1].closed


def test_sampling_champion_replays_because_its_rng_is_seeded(experiment, tmp_path):
    from games.sc2.sc2_policies import SC2LSTMPolicy

    SC2LSTMPolicy(get_spec("MoveToBeacon", preset="minigame"), hidden_size=4, seed=0).save(
        str(experiment / "policy_weights.yaml")
    )
    rows = _score(experiment, tmp_path / "a.jsonl", "--verify", "4")
    assert rows == _score(experiment, tmp_path / "b.jsonl")
    assert "sampled" in rows[0]["action_selection"]


def test_q_table_champion_is_scored_with_its_table(experiment, tmp_path):
    from framework.policies import EpsilonGreedyPolicy
    from games.sc2.actions import DISCRETE_ACTIONS

    weights = experiment / "policy_weights.yaml"
    EpsilonGreedyPolicy(get_spec("MoveToBeacon", preset="minigame"), DISCRETE_ACTIONS).save(str(weights))
    params = yaml.safe_load((experiment / "training_params.yaml").read_text())
    (experiment / "training_params.yaml").write_text(yaml.safe_dump({**params, "policy_type": "epsilon_greedy"}))

    # Fails to load if the .npz table is not copied with the weights; unseen states are random but seeded.
    rows = _score(experiment, tmp_path / "a.jsonl", "--verify", "4")
    assert rows[0]["policy_type"] == "epsilon_greedy"
    assert rows[0]["policy_sha256"] != hashlib.sha256(weights.read_bytes()).hexdigest()


def test_eval_model_mean_plays_the_search_mean(experiment, tmp_path):
    from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

    with pytest.raises(SystemExit, match="No search-mean weights"):
        _score(experiment, tmp_path / "none.jsonl", "--eval-model", "mean")
    mean = experiment / "policy_weights_mean.yaml"
    np.random.seed(1)
    SC2MultiHeadLinearPolicy(get_spec("MoveToBeacon", preset="minigame")).save(str(mean))

    rows = _score(experiment, tmp_path / "mean.jsonl", "--eval-model", "mean")
    assert rows[0]["model"] == "mean"
    assert rows[0]["policy_sha256"] == hashlib.sha256(mean.read_bytes()).hexdigest()

    # Unseeded, the mean's score goes to its own file, which `report` does not read.
    benchmark.main(["score", str(experiment), "--episodes", "2", "--eval-model", "mean"])
    assert (experiment / "results" / benchmark.MEAN_SCORE_FILE).exists()
    assert benchmark.collect_results([str(experiment)]) == []


def test_unseeded_scoring_stays_the_default(experiment):
    benchmark.main(["score", str(experiment), "--episodes", "3"])
    result = json.loads((experiment / "results" / benchmark.SCORE_FILE).read_text())
    assert result["episodes"] == 3 and "model" not in result
    assert _FakeClient.made[-1].seeded == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--out", "x.jsonl"],
        ["--verify", "1"],
        ["--seeds", "2"],
        ["--seeds", "0", "--out", "x.jsonl"],
        ["--seeds", "2", "--out", "x.jsonl", "--verify", "3"],
        ["--seeds", "2", "--out", "x.jsonl", "--episodes", "2"],
        ["--seeds", "2", "--out", "x.jsonl", "--seed-start", "-1"],
        ["--seeds", "2", "--out", "x.jsonl", "second_dir"],
    ],
)
def test_seeded_arguments_are_checked(arguments):
    with pytest.raises(SystemExit) as error:
        benchmark.main(["score", "some_dir", *arguments])
    assert error.value.code == 2
