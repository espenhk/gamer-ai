"""The replay extractor gives the live client's observation vector (issues #635, #643).

The same observations go through ``SC2Client`` and through ``extract_flat_obs``
as behaviour cloning calls it, and the vectors are compared feature by feature.
No PySC2 or SC2 binary is needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from games.sc2.client import _FU, SC2Client, _ObsExtractState, extract_flat_obs
from games.sc2.obs_spec import get_spec
from games.sc2.replay_bc import _has_neutral_targets

_SIZE = 64


class _Layers(np.ndarray):
    """A ``(layers, H, W)`` array indexable by layer name, like PySC2's."""

    NAMES = ("player_relative", "visibility_map", "camera", "unit_hit_points", "unit_hit_points_ratio", "unit_density")

    def __getitem__(self, key):
        if isinstance(key, str):
            return np.asarray(self)[self.NAMES.index(key)]
        return super().__getitem__(key)


def _layers(rng: np.random.Generator) -> _Layers:
    data = np.zeros((len(_Layers.NAMES), _SIZE, _SIZE), dtype=np.int32)
    # Own (1), neutral (3) and, on the other half, enemy (4) pixels.
    for value in (1, 3, 4):
        x, y = rng.integers(2, _SIZE - 6, size=2)
        data[0, y : y + 4, x : x + 4] = value
    data[1] = rng.integers(0, 3, size=(_SIZE, _SIZE))
    data[2, 10:30, 20:50] = 1
    for i in (3, 4, 5):
        data[i] = rng.integers(0, 200, size=(_SIZE, _SIZE))
    return data.view(_Layers)


def _units(rng: np.random.Generator) -> np.ndarray:
    units = np.zeros((4, _FU.weapon_cooldown + 1), dtype=np.int64)
    for row, alliance in zip(units, (1, 1, 3, 4)):
        row[_FU.unit_type] = 48
        row[_FU.alliance] = alliance
        row[_FU.health] = 45
        row[_FU.x], row[_FU.y] = rng.integers(0, _SIZE, size=2)
        row[_FU.is_selected] = alliance == 1
        row[_FU.weapon_cooldown] = rng.integers(0, 10)
    return units


def _observations(n: int = 4) -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "player": {"minerals": 50 + k, "food_used": 3, "food_cap": 15, "army_count": 2, "food_workers": 1},
            "feature_screen": _layers(rng),
            "feature_minimap": _layers(rng),
            "feature_units": _units(rng),
            "single_select": np.array([[48, 1, 45, 0, 0, 0, 0]]),
            "score_cumulative": np.arange(13) + k,
            "available_actions": np.array([0, 7, 331]),
            "alerts": np.array([1] * k),
            "upgrades": np.array([2]),
            "game_loop": np.array([8 * k]),
        }
        for k in range(n)
    ]


@pytest.mark.parametrize("preset", ["minigame", "ladder", "rich", "move_attack"])
@pytest.mark.parametrize("map_name", ["MoveToBeacon", "CollectMineralShards", "DefeatRoaches"])
def test_replay_and_live_observation_vectors_match(map_name, preset):
    spec = get_spec(map_name, preset=preset)
    client = SC2Client(map_name=map_name, obs_spec_preset=preset)
    info = SimpleNamespace(local_map_path=f"mini_games\\{map_name}.SC2Map")
    state = _ObsExtractState(neutral_targets=_has_neutral_targets(info))

    for step, ob in enumerate(_observations()):
        # What the client sent to get this observation (none before the first).
        last_fn_idx = (0, 1, 2, 2)[step]
        client._last_fn_idx = state.last_fn_idx = last_fn_idx
        live, _ = client._timestep_to_obs_info(SimpleNamespace(observation=ob, reward=0.0, last=lambda: False))
        replay, _ = extract_flat_obs(SimpleNamespace(observation=ob), spec.names, state=state)

        differing = {name: (a, b) for name, a, b in zip(spec.names, live.tolist(), replay.tolist()) if a != b}
        assert not differing, f"step {step}: (live, replay) {differing}"


@pytest.mark.parametrize("preset", ["minigame", "ladder", "rich"])
@pytest.mark.parametrize("map_name", ["MoveToBeacon", "CollectMineralShards"])
def test_neutral_targets_reach_the_replay_target_inputs(map_name, preset):
    """Issue #643: on these maps the beacon or shard is neutral."""
    spec = get_spec(map_name, preset=preset)
    ob = _observations(1)[0]
    screen = np.asarray(ob["feature_screen"]["player_relative"])

    vec, _ = extract_flat_obs(SimpleNamespace(observation=ob), spec.names, state=_ObsExtractState(neutral_targets=True))

    neutral_and_enemy = (screen == 3) | (screen == 4)
    assert vec[spec.names.index("screen_enemy_count")] == neutral_and_enemy.sum() > (screen == 4).sum()
    ys, xs = np.where(neutral_and_enemy)
    assert vec[spec.names.index("screen_enemy_cx")] == pytest.approx(xs.mean())
    assert vec[spec.names.index("screen_enemy_cy")] == pytest.approx(ys.mean())
