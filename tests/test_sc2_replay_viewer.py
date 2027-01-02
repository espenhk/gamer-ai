"""The SC2 episode recorder and replay viewer (issue #725).

No SC2 or PySC2: the fake client keeps the real ``SC2Client`` observation code
and fakes only the game behind it; env, policy loading and episodes are real.
"""

import gzip
import json
import re

import numpy as np
import pytest
import yaml

from games.sc2 import benchmark
from games.sc2.client import SC2Client
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy, SC2NeuralDQNPolicy
from games.sc2.tools import build_viewer, record_episodes
from games.sc2.tools.recording import MAX_EPISODES, read_recording

_MAP = "DefeatZerglingsAndBanelings"
_MARINE, _ZERGLING, _BANELING = 48, 105, 9
_SEEDS = [100_000, 100_001, 100_002]
_FN_IDS = [0, 1, 2, 3]


def _row(unit_type, alliance, x, y, health):
    row = np.zeros(29, dtype=np.int32)
    row[[0, 1, 2, 12, 13]] = [unit_type, alliance, health, x, y]
    return row


class _Timestep:
    def __init__(self, observation, last):
        self.observation = observation
        self.reward = 0.0
        self._last = last

    def last(self):
        return self._last


class _FakeGameClient(SC2Client):
    """A game that depends on its seed and the actions only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending = 0

    def check_episode_seed_support(self):
        pass

    def set_episode_seed(self, seed, episode=0):
        self._pending = seed

    def _observe(self):
        rows = [_row(_MARINE, 1, x, y, hp) for x, y, hp in self._marines]
        rows += [_row(kind, 4, x, y, 35) for kind, x, y in self._enemies]
        observation = {
            "feature_units": np.array(rows, dtype=np.int32).reshape(-1, 29),
            "score_cumulative": np.array([self._score]),
            "game_loop": np.array([8 * self._steps]),
        }
        return _Timestep(observation, self._steps >= self._length)

    def reset(self):
        rng = np.random.default_rng(self._pending)
        self._marines = [[int(rng.integers(5, 25)), int(rng.integers(10, 40)), 45] for _ in range(4)]
        self._enemies = [
            [_ZERGLING if i % 2 else _BANELING, int(rng.integers(35, 60)), int(rng.integers(10, 40))] for i in range(5)
        ]
        self._length = 5 + self._pending % 4
        self._steps, self._score = 0, 0
        self._unit_slots.reset()
        return self._timestep_to_obs_info(self._observe())

    def step(self, action):
        self._steps += 1
        self._last_fn_idx = int(action[0])
        self._score += 5 * (int(action[0]) % 2) + 1
        for marine in self._marines:
            marine[0] = min(marine[0] + 1 + int(action[0]) % 3, 63)
            marine[2] -= 2
        timestep = self._observe()
        obs, info = self._timestep_to_obs_info(timestep)
        return obs, 0.0, timestep.last(), info

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_game(monkeypatch):
    monkeypatch.setattr("games.sc2.env.SC2Client", _FakeGameClient)


def _experiment(root, policy_type, name=None):
    """An experiment folder with weights saved by the policy's own ``save``."""
    run = root / (name or policy_type)
    run.mkdir(parents=True)
    params = {"map_name": _MAP, "policy_type": policy_type, "agent_race": "terran", "in_game_episode_s": 600.0}
    spec = get_spec(_MAP)
    if policy_type == "sc2_neural_dqn":
        params["policy_params"] = {"hidden_sizes": [8]}
        SC2NeuralDQNPolicy(spec, hidden_sizes=[8], race="terran", seed=3).save(str(run / "policy_weights.yaml"))
    else:
        params["policy_params"] = {"fn_subset": _FN_IDS}
        rng = np.random.default_rng(1)
        SC2MultiHeadLinearPolicy(
            spec,
            fn_weights=rng.standard_normal((len(_FN_IDS), spec.dim)),
            spatial_weights=rng.standard_normal((2, spec.dim)),
            fn_ids=_FN_IDS,
        ).save(str(run / "policy_weights.yaml"))
    (run / "training_params.yaml").write_text(yaml.safe_dump(params))
    return run


def _files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def _record(run, out, **kwargs):
    record_episodes.record(str(run), out, kwargs.pop("seeds", _SEEDS), **kwargs)
    return read_recording(out)


@pytest.mark.parametrize("policy_type", ["sc2_cmaes", "sc2_genetic", "sc2_neural_dqn"])
def test_recording_schema_score_and_determinism(tmp_path, policy_type):
    run = _experiment(tmp_path, policy_type)
    before = _files(run)
    recording = _record(run, tmp_path / "a.json.gz", verify=True)

    assert _files(run) == before  # nothing written into the experiment folder
    assert recording["policy_type"] == policy_type and recording["map_name"] == _MAP
    assert recording["settings"]["episode_seeding"] == benchmark.EPISODE_SEEDING
    assert recording["screen_size"] == 64 and len(recording["policy_sha256"]) == 64
    assert [e["seed"] for e in recording["episodes"]] == _SEEDS
    for episode in recording["episodes"]:
        frames = episode["frames"]
        # One frame per env step (the warm-up included) and the end state.
        assert len(frames) == episode["steps"] + 1 == 5 + episode["seed"] % 4 + 1
        assert frames[0]["warmup"] == 1 and "action" not in frames[-1]
        assert frames[-1]["score"] == episode["score"] and not episode["truncated"]
        assert len(frames[0]["own"]) == 4 and len(frames[0]["enemy"]) == 5 and frames[0]["neutral"] == []
        unit_type, x, y, health = frames[0]["own"][0]
        assert unit_type == _MARINE and 0 <= x < 64 and 0 <= y < 64 and health == 45
        assert frames[1]["own"][0][3] == 43
        for frame in frames[:-1]:
            assert str(frame["action"]) in recording["functions"] and str(frame["sent"]) in recording["functions"]
            assert len(frame["args"]) == 3 and frame["deferred"] == 0
    assert set(recording["unit_types"]) == {str(_MARINE), str(_ZERGLING), str(_BANELING)}

    _record(run, tmp_path / "b.json.gz")
    assert (tmp_path / "a.json.gz").read_bytes() == (tmp_path / "b.json.gz").read_bytes()
    assert not (tmp_path / "a.json.gz.partial").exists()


def test_recording_reproduces_the_scored_episodes(tmp_path):
    run = _experiment(tmp_path, "sc2_cmaes")
    scored = tmp_path / "scored.jsonl"
    benchmark.score_seeded(run, range(_SEEDS[0], _SEEDS[0] + 3), scored)
    _record(run, tmp_path / "a.json.gz", check=str(scored))

    rows = [json.loads(line) for line in scored.read_text().splitlines()]
    rows[1]["action_hash"] = "0" * 16
    scored.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="seed 100001: action_hash"):
        _record(run, tmp_path / "b.json.gz", check=str(scored))
    assert not (tmp_path / "b.json.gz").exists()

    with pytest.raises(SystemExit, match="no score for seed"):
        _record(run, tmp_path / "c.json.gz", check=str(scored), seeds=[7])
    other = _experiment(tmp_path, "sc2_neural_dqn")
    with pytest.raises(SystemExit, match="scored differently: policy_sha256"):
        _record(other, tmp_path / "d.json.gz", check=str(scored))


def test_weights_file_with_a_long_run_config(tmp_path):
    run = _experiment(tmp_path, "sc2_genetic")
    params = yaml.safe_load((run / "training_params.yaml").read_text())
    weights = tmp_path / "copy.yaml"
    weights.write_bytes((run / "policy_weights.yaml").read_bytes())

    with pytest.raises(SystemExit, match="--params"):
        _record(weights, tmp_path / "a.json.gz")
    config = tmp_path / "long.yaml"
    config.write_text(yaml.safe_dump({"base_name": "x", "training_params": params}))
    recording = _record(weights, tmp_path / "a.json.gz", params_file=str(config), label="gen 100")
    assert recording["label"] == "gen 100" and recording["run"] == "copy"


def test_unsettled_old_grid_folder_is_refused_without_a_traceback(tmp_path):
    run = _experiment(tmp_path, "sc2_cmaes")
    with open(run / "training_params.yaml", "a") as f:
        f.write("population_size: 12\n")
    for source in (run, run / "policy_weights.yaml"):
        with pytest.raises(SystemExit, match="settings_format"):
            _record(source, tmp_path / "a.json.gz")


def test_viewer_says_what_it_leaves_out(tmp_path, recordings):
    recording = read_recording(recordings[0])
    assert "missing" not in _data(_build(recordings[:1], tmp_path / "a.html"))["about"]
    recording["episodes"][0]["units_dropped"] = 7
    recording["episodes"][0]["frames"][0]["enemy"] = [[1000 + i, 10, 10, 1] for i in range(70)]
    (tmp_path / "full.json").write_text(json.dumps(recording))
    about = _data(_build([str(tmp_path / "full.json")], tmp_path / "b.html"))["about"]
    assert "(7 in all)" in about and "unit kinds past the first 64 are not drawn" in about


def test_weights_that_do_not_fit_are_refused(tmp_path):
    run = _experiment(tmp_path, "sc2_genetic")
    params = yaml.safe_load((run / "training_params.yaml").read_text())
    params["policy_params"] = {"fn_subset": [0, 2]}  # saved with _FN_IDS
    (run / "training_params.yaml").write_text(yaml.safe_dump(params))
    with pytest.raises(ValueError, match="fn_subset"):
        _record(run, tmp_path / "a.json.gz")


def test_experiment_folder_opens_from_outside_the_repository(tmp_path, monkeypatch):
    run = _experiment(tmp_path, "sc2_genetic")
    monkeypatch.chdir(tmp_path)
    assert _record(run, tmp_path / "a.json.gz", seeds=_SEEDS[:1])["run"] == "sc2_genetic"


def test_recording_is_bounded(tmp_path, monkeypatch):
    run = _experiment(tmp_path, "sc2_cmaes")
    original = record_episodes.EpisodeRecorder.__init__

    def small(self, env, screen_size):
        original(self, env, screen_size, max_steps=3, max_units=2)

    monkeypatch.setattr(record_episodes.EpisodeRecorder, "__init__", small)
    recording = _record(run, tmp_path / "a.json.gz")

    for episode in recording["episodes"]:
        assert episode["truncated"] and len(episode["frames"]) == 3
        # Play went on past the cap, so the score is the episode's.
        assert episode["steps"] > 3 and episode["score"] > episode["frames"][-1]["score"]
        assert episode["units_dropped"] > 0
        assert all(len(f["own"]) == 2 and len(f["enemy"]) == 2 for f in episode["frames"])

    with pytest.raises(SystemExit, match="seeds"):
        _record(run, tmp_path / "b.json.gz", seeds=list(range(MAX_EPISODES + 1)))
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        _record(run, tmp_path / "a.json.gz")


# ---------------------------------------------------------------------------
# viewer
# ---------------------------------------------------------------------------


@pytest.fixture
def recordings(tmp_path):
    paths = []
    for policy_type in ("sc2_cmaes", "sc2_neural_dqn"):
        path = tmp_path / f"{policy_type}.json.gz"
        _record(_experiment(tmp_path, policy_type), path)
        paths.append(str(path))
    return paths


def _data(page):
    return json.loads(re.search(r'<script type="application/json" class="data">(.*?)</script>', page, re.S).group(1))


def _build(recordings, out, *extra):
    build_viewer.main([*recordings, "--out", str(out), *extra])
    return out.read_text(encoding="utf-8")


def test_viewer_is_one_self_contained_deterministic_page(tmp_path, recordings):
    page = _build(recordings, tmp_path / "a.html")
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    assert _build(recordings, tmp_path / "b.html") == page
    for forbidden in ("http", " src=", "href=", "url(", "@import", "<link", "__DATA__", "__FIELDS__"):
        assert forbidden not in page
    assert "prefers-color-scheme:dark" in page and "width=device-width" in page

    data = _data(page)
    assert data["policies"] == ["sc2_cmaes (sc2_cmaes)", "sc2_neural_dqn (sc2_neural_dqn)"]
    assert [s["seed"] for s in data["seeds"]] == _SEEDS
    first = read_recording(recordings[0])["episodes"][0]
    shown = data["seeds"][0]["ep"][0]
    assert shown["score"] == first["score"] and len(shown["u"]) == len(first["frames"])
    assert len(shown["u"][0]) == 4 * 9  # nine units, four characters each
    assert shown["o"][-1] == 0 and shown["o"][1][0] == first["frames"][1]["action"]
    assert page.count('class="field"') == 2


def test_viewer_takes_one_recording_and_only_shared_seeds(tmp_path, recordings):
    one = _build(recordings[:1], tmp_path / "one.html", "--label", "learned")
    assert one.count('class="field"') == 1 and _data(one)["policies"] == ["learned"]

    shorter = read_recording(recordings[1])
    shorter["episodes"] = shorter["episodes"][1:]
    (tmp_path / "short.json").write_text(json.dumps(shorter))
    data = _data(_build([recordings[0], str(tmp_path / "short.json")], tmp_path / "two.html"))
    assert [s["seed"] for s in data["seeds"]] == _SEEDS[1:]

    for key, value in (("map_name", "MoveToBeacon"), ("settings", {"episode_seeding": 1})):
        (tmp_path / "other.json").write_text(json.dumps({**shorter, key: value}))
        with pytest.raises(SystemExit, match="different maps|one seed is not one episode"):
            _build([recordings[0], str(tmp_path / "other.json")], tmp_path / "no.html")
    (tmp_path / "bad.json").write_bytes(gzip.compress(b"{}"))
    with pytest.raises(SystemExit, match="not an SC2 episode recording"):
        _build([str(tmp_path / "bad.json")], tmp_path / "no.html")


def test_viewer_data_cannot_leave_its_script_element(tmp_path, recordings):
    hostile = "</script><!--<script>alert(1)</script>&amp;__DATA__"
    recording = read_recording(recordings[0])
    recording["label"] = recording["map_name"] = hostile
    recording["unit_types"] = {key: hostile for key in recording["unit_types"]}
    (tmp_path / "hostile.json").write_text(json.dumps(recording))
    page = _build([str(tmp_path / "hostile.json")], tmp_path / "a.html")

    # Only the template's own two script elements end, and no comment opens.
    assert page.count("</script>") == 2 and page.count("<script") == 2
    assert "<!--" not in page and "alert(1)</" not in page
    assert _data(page)["policies"] == [hostile] and _data(page)["map"] == hostile
    assert "&lt;/script&gt;" in page.split("<title>")[1].split("</title>")[0]


def test_fragment_is_the_block_without_the_page(tmp_path, recordings):
    page = _build(recordings, tmp_path / "page.html")
    fragment = _build(recordings, tmp_path / "fragment.html", "--fragment")

    assert fragment.startswith('<div class="sc2rp" data-count="2">') and fragment.rstrip().endswith("</div>")
    for tag in ("<!doctype", "<html", "<head", "<body", "<meta", "<title"):
        assert tag not in fragment
    assert fragment in page and _data(fragment) == _data(page)
