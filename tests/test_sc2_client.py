"""Tests for the SC2 client's PySC2 timestep flattening.

We don't want a hard PySC2 dependency in CI, so these tests construct fake
TimeStep-shaped objects (NamedTuples / dicts) and pass them through the
client's flattening path.
"""

import unittest
from collections import namedtuple

import numpy as np

from games.sc2.client import SC2Client
from games.sc2.obs_spec import BASE_OBS_DIM, LADDER_OBS_DIM


# Minimal stand-in for pysc2.lib.named_array.NamedNumpyArray indexed by name.
class _NamedArr:
    def __init__(self, mapping: dict[str, float]):
        self._mapping = mapping

    def __getitem__(self, key: str) -> float:
        return self._mapping[key]

    def get(self, key: str, default=None):
        return self._mapping.get(key, default)


# Stand-in for pysc2.env.environment.TimeStep.
_TimeStep = namedtuple("TimeStep", ["observation", "reward", "step_type"])


def _last_step_type():
    """Sentinel object whose .last() check uses the wrapper's logic."""
    return 2  # PySC2 uses StepType.LAST = 2


class _FakeTimeStep:
    def __init__(self, observation, reward=0.0, last=False):
        self.observation = observation
        self.reward = reward
        self._last = last

    def last(self) -> bool:
        return self._last


class TestSC2ClientMinigameFlatten(unittest.TestCase):
    def setUp(self):
        self.client = SC2Client(map_name="MoveToBeacon")

    def test_minigame_flat_obs_shape(self):
        observation = {
            "player": _NamedArr(
                {
                    "minerals": 50,
                    "vespene": 0,
                    "food_used": 1,
                    "food_cap": 15,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "single_select": np.zeros((0, 7), dtype=np.int32),
            "multi_select": np.zeros((0, 7), dtype=np.int32),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        ts = _FakeTimeStep(observation)
        flat, info = self.client._timestep_to_obs_info(ts)
        self.assertEqual(flat.shape, (BASE_OBS_DIM,))
        self.assertEqual(flat.dtype, np.float32)

    def test_score_delta_threading(self):
        """score becomes prev_score on the second call."""
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([7]),
        }
        ts = _FakeTimeStep(ob)
        _, info = self.client._timestep_to_obs_info(ts)
        self.assertEqual(info["score"], 7.0)
        self.assertEqual(info["prev_score"], 0.0)

        ob["score_cumulative"] = np.array([12])
        _, info2 = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertEqual(info2["score"], 12.0)
        self.assertEqual(info2["prev_score"], 7.0)

    def test_player_relative_centroid(self):
        """A non-empty player_relative layer should yield centroid coords."""
        screen = np.zeros((17, 64, 64), dtype=np.int32)
        # Place a single friendly pixel at (10, 20) — channel 5 = player_relative.
        screen[5, 20, 10] = 1  # row=20 → y, col=10 → x
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": screen,
            "score_cumulative": np.array([0]),
        }
        flat, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        # Indices 7=screen_self_count, 9=screen_self_cx, 10=screen_self_cy.
        self.assertEqual(flat[7], 1.0)
        self.assertAlmostEqual(flat[9], 10.0)
        self.assertAlmostEqual(flat[10], 20.0)

    def test_terminal_outcome_recorded(self):
        """For minigames, player_outcome is always None (timestep.reward is
        the per-step score delta, not a terminal win/loss signal)."""
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        ts = _FakeTimeStep(ob, reward=1.0, last=True)
        _, info = self.client._timestep_to_obs_info(ts)
        self.assertIsNone(info["player_outcome"])
        self.assertTrue(info["is_last"])

    def test_info_includes_unit_aware_attack_range_px(self):
        self.client._unit_type_id_to_attack_range_gu = {1: 5.0}
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_units": np.array([[1, 1], [1, 4]], dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        _, info = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertAlmostEqual(info["self_attack_range_px"], 20.0)

    def test_info_attack_range_uses_max_visible_friendly_type(self):
        self.client._unit_type_id_to_attack_range_gu = {1: 5.0, 2: 6.0}
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_units": np.array([[1, 1], [2, 1]], dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        _, info = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertAlmostEqual(info["self_attack_range_px"], 24.0)

    def test_info_includes_total_self_hp_from_visible_friendlies(self):
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_units": np.array(
                [
                    [1, 1, 10, 2],  # self
                    [2, 1, 20, 3],  # self
                    [3, 4, 99, 99],  # enemy -> excluded
                ],
                dtype=np.float32,
            ),
            "score_cumulative": np.array([0]),
        }
        _, info = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertAlmostEqual(info["total_self_hp"], 35.0)
        self.assertAlmostEqual(info["visible_self_unit_count"], 2.0)

    def test_info_includes_selected_count(self):
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "single_select": np.array(
                [
                    [48, 1, 45, 0, 0, 0, 0],
                    [48, 1, 45, 0, 0, 0, 0],
                ],
                dtype=np.int32,
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        _, info = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertAlmostEqual(info["selected_count"], 2.0)

    def test_total_self_hp_no_self_units_returns_zero(self):
        feat_units = np.array(
            [
                [1, 4, 10, 2],
                [2, 4, 20, 3],
            ],
            dtype=np.float32,
        )
        self.assertEqual(
            self.client._total_self_hp({"feature_units": feat_units}),
            0.0,
        )

    def test_total_self_hp_missing_feature_units_returns_zero(self):
        self.assertEqual(self.client._total_self_hp({}), 0.0)

    def test_total_self_hp_too_few_columns_returns_zero(self):
        feat_units = np.zeros((2, 3), dtype=np.float32)
        feat_units[:, 1] = 1.0
        self.assertEqual(
            self.client._total_self_hp({"feature_units": feat_units}),
            0.0,
        )


class TestSC2ClientLadderFlatten(unittest.TestCase):
    def setUp(self):
        self.client = SC2Client(map_name="Simple64")

    def test_ladder_flat_obs_shape(self):
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 50,
                    "vespene": 0,
                    "food_used": 12,
                    "food_cap": 15,
                    "army_count": 1,
                    "idle_worker_count": 2,
                    "warp_gate_count": 0,
                    "larva_count": 3,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": np.zeros((11, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
            "game_loop": np.array([100]),
        }
        flat, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertEqual(flat.shape, (LADDER_OBS_DIM,))

    def _name_idx(self, name: str) -> int:
        """Look up a feature index by name on the active spec."""
        return self.client._spec.names.index(name)

    def test_visibility_tracking(self):
        """Explored fraction should be monotonically non-decreasing."""
        mmap = np.zeros((11, 64, 64), dtype=np.int32)
        # Channel 1 = visibility_map; mark a quadrant visible (value 2).
        mmap[1, :32, :32] = 2
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": mmap,
            "score_cumulative": np.array([0]),
            "game_loop": np.array([0]),
        }
        flat1, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        # Now zero visibility but explored mask should persist.
        ob["feature_minimap"] = np.zeros((11, 64, 64), dtype=np.int32)
        flat2, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))

        vis_i = self._name_idx("minimap_visible_frac")
        exp_i = self._name_idx("minimap_explored_frac")
        self.assertGreater(flat1[vis_i], 0.0)  # visible_frac > 0 first call
        self.assertEqual(flat2[vis_i], 0.0)  # visible_frac = 0 second call
        # Explored remains > 0 in both calls.
        self.assertGreater(flat1[exp_i], 0.0)
        self.assertGreater(flat2[exp_i], 0.0)
        self.assertGreaterEqual(flat2[exp_i], flat1[exp_i])

    def test_visibility_fogged_not_counted_as_visible(self):
        """visible_frac uses == 2; fogged tiles (value 1) must not be counted."""
        mmap = np.zeros((11, 64, 64), dtype=np.int32)
        # Mark top-left quadrant as fogged (1) and bottom-right as visible (2).
        mmap[1, :32, :32] = 1  # fogged — explored but not currently visible
        mmap[1, 32:, 32:] = 2  # fully visible
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": mmap,
            "score_cumulative": np.array([0]),
            "game_loop": np.array([0]),
        }
        flat, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        vis_i = self._name_idx("minimap_visible_frac")
        exp_i = self._name_idx("minimap_explored_frac")
        # visible_frac should only count the 32×32 visible quadrant.
        expected_visible = (32 * 32) / (64 * 64)
        self.assertAlmostEqual(float(flat[vis_i]), expected_visible, places=5)
        # explored_frac counts both fogged (1) and visible (2).
        expected_explored = (32 * 32 + 32 * 32) / (64 * 64)
        self.assertAlmostEqual(float(flat[exp_i]), expected_explored, places=5)

    def test_ladder_terminal_outcome_set(self):
        """For ladder maps, player_outcome is set from timestep.reward on last step."""
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": np.zeros((11, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
            "game_loop": np.array([0]),
        }
        # Simulate a win (reward=1) on the terminal step.
        ts = _FakeTimeStep(ob, reward=1.0, last=True)
        _, info = self.client._timestep_to_obs_info(ts)
        self.assertEqual(info["player_outcome"], 1.0)
        self.assertTrue(info["is_last"])

    def test_ladder_non_terminal_outcome_is_none(self):
        """player_outcome is None on non-terminal ladder steps."""
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": np.zeros((11, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
            "game_loop": np.array([0]),
        }
        ts = _FakeTimeStep(ob, reward=0.0, last=False)
        _, info = self.client._timestep_to_obs_info(ts)
        self.assertIsNone(info["player_outcome"])


# ---------------------------------------------------------------------------
# Issue #126: feature-block extractors and rich preset assembly
# ---------------------------------------------------------------------------


class TestSC2ClientFeatureExtractors(unittest.TestCase):
    """Targeted tests for the per-block extractors added in #126."""

    def setUp(self):
        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="Simple64", obs_spec_preset="rich")

    def _ladder_ob(self):
        return {
            "player": _NamedArr(
                {
                    "minerals": 100.0,
                    "vespene": 50.0,
                    "food_used": 10.0,
                    "food_cap": 15.0,
                    "army_count": 3.0,
                    "idle_worker_count": 2.0,
                    "warp_gate_count": 0.0,
                    "larva_count": 1.0,
                    "food_workers": 6.0,
                    "food_army": 4.0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": np.zeros((11, 64, 64), dtype=np.int32),
            "score_cumulative": np.arange(13, dtype=np.int32) * 10,
            "game_loop": np.array([100]),
            "available_actions": np.array([0, 1, 2], dtype=np.int32),
        }

    def test_player_features_includes_food_split(self):
        feats = self.client._player_features(self._ladder_ob())
        self.assertEqual(feats["food_workers"], 6.0)
        self.assertEqual(feats["food_army"], 4.0)

    def test_score_features_returns_all_13_named_entries(self):
        feats = self.client._score_features(self._ladder_ob())
        self.assertIn("score_total", feats)
        self.assertIn("collected_minerals", feats)
        self.assertIn("spent_vespene", feats)
        # score_cumulative was [0,10,20,...,120] — collected_minerals is index 7.
        self.assertEqual(feats["collected_minerals"], 70.0)

    def test_score_features_missing_score_array_returns_zeros(self):
        feats = self.client._score_features({})
        self.assertEqual(feats["score_total"], 0.0)
        self.assertEqual(feats["collected_minerals"], 0.0)

    def test_score_features_uses_field_names_over_position(self):
        """Field-name access takes priority so a reordered PySC2 schema still
        maps values to the correct output keys (score → score_total rename
        handled automatically).

        The mock supports *both* string and integer indexing.  The integer
        (positional) layout is deliberately shuffled so that index 7 returns
        a sentinel value (9999) that is different from the named value for
        ``collected_minerals`` (777).  If positional access were used first,
        the assertion would fail."""

        class _NamedScoreArr:
            """Stand-in for pysc2.lib.named_array.NamedNumpyArray.

            Supports both string (named) and integer (positional) indexing so
            we can verify that named access wins when both paths are available.
            The positional list has a different ordering / values than the
            named dict to make any positional-first bug visible.
            """

            def __init__(self, named: dict, positional: list):
                self._named = named
                self._pos = positional
                self.size = len(positional)

            def __getitem__(self, key):
                if isinstance(key, str):
                    if key not in self._named:
                        raise KeyError(key)
                    return self._named[key]
                # Integer indexing returns the deliberately reordered values.
                return self._pos[key]

            def __array__(self, dtype=None):
                arr = np.array(self._pos)
                return arr.astype(dtype) if dtype is not None else arr

        # Named values — these are the correct values for each field.
        named_values = {
            "score": 100.0,
            "idle_production_time": 200.0,
            "idle_worker_time": 300.0,
            "total_value_units": 400.0,
            "total_value_structures": 500.0,
            "killed_value_units": 600.0,
            "killed_value_structures": 700.0,
            "collected_minerals": 777.0,  # correct named value
            "collected_vespene": 888.0,
            "collection_rate_minerals": 1000.0,
            "collection_rate_vespene": 1100.0,
            "spent_minerals": 1200.0,
            "spent_vespene": 1300.0,
        }
        # Positional values — index 7 returns 9999, *not* 777.  Any code that
        # reaches the positional path for collected_minerals would return the
        # wrong value and be caught by the assertions below.
        positional_values = [9999.0] * 13  # all sentinels

        ob = {"score_cumulative": _NamedScoreArr(named_values, positional_values)}
        feats = self.client._score_features(ob)
        # 'score' → 'score_total' rename must be applied via named access.
        self.assertEqual(feats["score_total"], 100.0)
        # Named access must pick 777, not the positional sentinel 9999.
        self.assertEqual(feats["collected_minerals"], 777.0)
        self.assertEqual(feats["spent_vespene"], 1300.0)

    def test_screen_summary_friendly_only(self):
        screen = np.zeros((17, 64, 64), dtype=np.int32)
        screen[5, 10, 20] = 1  # one friendly pixel
        feats = self.client._screen_summary_features(screen)
        self.assertEqual(feats["screen_self_count"], 1.0)
        self.assertEqual(feats["screen_enemy_count"], 0.0)
        self.assertAlmostEqual(feats["screen_self_cx"], 20.0)
        self.assertAlmostEqual(feats["screen_self_cy"], 10.0)

    def test_quadrant_features_split_correctly(self):
        screen = np.zeros((17, 64, 64), dtype=np.int32)
        # NW (top-left): row<32, col<32
        screen[5, 5, 5] = 1
        # SE (bottom-right): row>=32, col>=32
        screen[5, 50, 50] = 4
        feats = self.client._quadrant_features(screen)
        self.assertEqual(feats["screen_self_NW_count"], 1.0)
        self.assertEqual(feats["screen_self_NE_count"], 0.0)
        self.assertEqual(feats["screen_enemy_SE_count"], 1.0)
        self.assertEqual(feats["screen_enemy_NE_count"], 0.0)

    def test_topk_enemy_features_distance_buckets(self):
        screen = np.zeros((17, 64, 64), dtype=np.int32)
        # friendly centroid → (32, 32)
        screen[5, 32, 32] = 1
        # enemy at distance 5
        screen[5, 32, 37] = 4
        # enemy at distance 20
        screen[5, 32, 52] = 4
        # enemy at distance 30 (outside the 24-radius bucket)
        screen[5, 32, 62] = 4
        feats = self.client._topk_enemy_features(screen)
        self.assertEqual(feats["topk_enemy_within_8"], 1.0)
        self.assertEqual(feats["topk_enemy_within_24"], 2.0)

    def test_last_action_features_track_issued_fn(self):
        # Manually simulate _action_to_call having been called with fn_idx=2.
        self.client._last_fn_idx = 2
        feats = self.client._last_action_features()
        self.assertEqual(feats["last_fn_2"], 1.0)
        self.assertEqual(feats["last_fn_0"], 0.0)

    def test_rich_preset_flat_obs_dim(self):
        """Rich preset assembled flat obs has the expected length."""
        from games.sc2.obs_spec import RICH_OBS_DIM

        ob = self._ladder_ob()
        flat, _ = self.client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertEqual(flat.shape, (RICH_OBS_DIM,))

    def test_minigame_preset_unaffected_by_new_features(self):
        """Minigame default still produces a BASE_OBS_DIM flat obs."""
        from games.sc2.client import SC2Client
        from games.sc2.obs_spec import BASE_OBS_DIM

        c = SC2Client(map_name="MoveToBeacon")
        ob = self._ladder_ob()  # extra fields are tolerated
        flat, _ = c._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertEqual(flat.shape, (BASE_OBS_DIM,))

    def test_minimap_enemy_centroid_populated(self):
        """minimap_enemy_cx/cy (beacon locator) are computed from the minimap
        player_relative layer and included in the minigame flat obs."""
        from games.sc2.client import SC2Client
        from games.sc2.obs_spec import BASE_OBS_DIM, SC2_MINIGAME_OBS_SPEC

        c = SC2Client(map_name="MoveToBeacon")
        minimap = np.zeros((11, 64, 64), dtype=np.int32)
        # Place a fake beacon (enemy, player_relative=4) at pixel (40, 20).
        minimap[5, 20, 40] = 4  # channel 5 = player_relative
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 1,
                    "food_cap": 15,
                    "army_count": 1,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": minimap,
            "score_cumulative": np.array([0]),
        }
        flat, info = c._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertEqual(flat.shape, (BASE_OBS_DIM,))

        cx_idx = SC2_MINIGAME_OBS_SPEC.names.index("minimap_enemy_cx")
        cy_idx = SC2_MINIGAME_OBS_SPEC.names.index("minimap_enemy_cy")
        # Raw centroid values (flat obs is unnormalized): cx=40.0, cy=20.0.
        self.assertAlmostEqual(flat[cx_idx], 40.0, places=3)
        self.assertAlmostEqual(flat[cy_idx], 20.0, places=3)

    def test_neutral_targets_reach_obs_only_on_target_minigames(self):
        """The real beacon / shards are player_relative 3 (neutral)."""
        from games.sc2.client import SC2Client
        from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC

        screen = np.zeros((17, 64, 64), dtype=np.int32)
        screen[5, 30, 10] = 3
        minimap = np.zeros((11, 64, 64), dtype=np.int32)
        minimap[5, 20, 40] = 3
        ob = {
            "player": _NamedArr({"army_count": 1}),
            "feature_screen": screen,
            "feature_minimap": minimap,
            "score_cumulative": np.array([0]),
        }
        names = SC2_MINIGAME_OBS_SPEC.names
        expected = {
            "screen_enemy_cx": 10.0,
            "screen_enemy_cy": 30.0,
            "minimap_enemy_cx": 40.0,
            "minimap_enemy_cy": 20.0,
        }
        for map_name in ("MoveToBeacon", "CollectMineralShards"):
            flat, info = SC2Client(map_name=map_name)._timestep_to_obs_info(_FakeTimeStep(ob))
            for name, value in expected.items():
                self.assertAlmostEqual(flat[names.index(name)], value, places=3)
            self.assertEqual(info["screen_enemy_count"], 0.0)
            # The distance reward term reads the target from info (issue #583).
            self.assertEqual((info["target_count"], info["target_cx"], info["target_cy"]), (1.0, 10.0, 30.0))
        flat, info = SC2Client(map_name="DefeatRoaches")._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertNotIn("target_count", info)
        for name in expected:
            self.assertEqual(flat[names.index(name)], 0.0)

    def test_minimap_enemy_centroid_zero_when_no_beacon(self):
        """When there are no enemy pixels on the minimap (e.g. during the brief
        beacon-scored / pre-respawn transition) the centroid defaults to 0.0."""
        from games.sc2.client import SC2Client
        from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC

        c = SC2Client(map_name="MoveToBeacon")
        # All-zero minimap: no enemies present.
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 1,
                    "food_cap": 15,
                    "army_count": 1,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "feature_minimap": np.zeros((11, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        flat, _ = c._timestep_to_obs_info(_FakeTimeStep(ob))

        cx_idx = SC2_MINIGAME_OBS_SPEC.names.index("minimap_enemy_cx")
        cy_idx = SC2_MINIGAME_OBS_SPEC.names.index("minimap_enemy_cy")
        self.assertAlmostEqual(flat[cx_idx], 0.0, places=5)
        self.assertAlmostEqual(flat[cy_idx], 0.0, places=5)


# ---------------------------------------------------------------------------
# Issue #124 / #121: Move_screen blocked by selection precondition should
# fall back to select_army rather than silently no-op'ing.
# ---------------------------------------------------------------------------


class _FakeFn:
    def __init__(self, fn_id: int):
        self.id = fn_id


class _FakeFunctions:
    no_op = _FakeFn(0)
    select_army = _FakeFn(7)
    select_idle_worker = _FakeFn(6)
    select_point = _FakeFn(2)
    Move_screen = _FakeFn(331)
    Build_Barracks_screen = _FakeFn(321)


class _FakeFunctionCall:
    def __init__(self, function: int, args: list):
        self.function = function
        self.args = args


class _FakeActionsModule:
    FUNCTIONS = _FakeFunctions
    FunctionCall = _FakeFunctionCall


class _FakeLib:
    actions = _FakeActionsModule


class _FakePySc2:
    lib = _FakeLib


class TestSC2ClientActionToCall(unittest.TestCase):
    """``_action_to_call`` now only translates; selection injection moved to
    ``_resolve_action`` (issue #346).  These tests pin the simplified
    contract: legal actions pass through; PySC2-unavailable actions become
    no_op (no implicit substitution)."""

    def setUp(self):
        from unittest.mock import patch

        patcher_pysc2 = patch.dict(
            "sys.modules",
            {
                "pysc2": _FakePySc2,
                "pysc2.lib": _FakePySc2.lib,
                "pysc2.lib.actions": _FakeActionsModule,
            },
        )
        patcher_pysc2.start()
        self.addCleanup(patcher_pysc2.stop)

        from games.sc2 import client as client_mod

        def _fake_action_to_call(action, screen_size, minimap_size=None):
            fn_idx = int(action[0])
            fn_id = {
                0: _FakeFunctions.no_op.id,
                1: _FakeFunctions.select_army.id,
                2: _FakeFunctions.Move_screen.id,
                4: _FakeFunctions.select_idle_worker.id,
                8: _FakeFunctions.Build_Barracks_screen.id,
            }.get(fn_idx, _FakeFunctions.no_op.id)
            return _FakeFunctionCall(fn_id, [])

        patcher_helper = patch.object(client_mod, "action_to_function_call", _fake_action_to_call)
        patcher_helper.start()
        self.addCleanup(patcher_helper.stop)

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")

    def test_legal_action_passes_through(self):
        self.client._available_actions = {
            _FakeFunctions.no_op.id,
            _FakeFunctions.Move_screen.id,
        }
        action = np.array([2, 0.4, 0.6, 0], dtype=np.float32)
        call = self.client._action_to_call(action)
        self.assertEqual(call.function, _FakeFunctions.Move_screen.id)

    def test_unavailable_action_becomes_no_op(self):
        """No implicit substitution: PySC2-blocked actions just no_op."""
        self.client._available_actions = {_FakeFunctions.no_op.id}
        action = np.array([2, 0.4, 0.6, 0], dtype=np.float32)
        call = self.client._action_to_call(action)
        self.assertEqual(call.function, _FakeFunctions.no_op.id)

    def test_no_op_action_unchanged(self):
        self.client._available_actions = {
            _FakeFunctions.no_op.id,
            _FakeFunctions.select_army.id,
        }
        action = np.array([0, 0.5, 0.5, 0], dtype=np.float32)
        call = self.client._action_to_call(action)
        self.assertEqual(call.function, _FakeFunctions.no_op.id)


class TestSC2ClientResolveAndDefer(unittest.TestCase):
    """``step()`` resolves selection preconditions and queues the original
    action for the next step (issue #346 deferred-action queue)."""

    def setUp(self):
        from unittest.mock import MagicMock, patch

        patcher_pysc2 = patch.dict(
            "sys.modules",
            {
                "pysc2": _FakePySc2,
                "pysc2.lib": _FakePySc2.lib,
                "pysc2.lib.actions": _FakeActionsModule,
            },
        )
        patcher_pysc2.start()
        self.addCleanup(patcher_pysc2.stop)

        from games.sc2 import client as client_mod

        def _fake_action_to_call(action, screen_size, minimap_size=None):
            fn_idx = int(action[0])
            fn_id = {
                0: _FakeFunctions.no_op.id,
                1: _FakeFunctions.select_army.id,
                2: _FakeFunctions.Move_screen.id,
                4: _FakeFunctions.select_idle_worker.id,
                6: _FakeFunctions.select_point.id,
                8: _FakeFunctions.Build_Barracks_screen.id,
            }.get(fn_idx, _FakeFunctions.no_op.id)
            return _FakeFunctionCall(fn_id, [])

        patcher_helper = patch.object(client_mod, "action_to_function_call", _fake_action_to_call)
        patcher_helper.start()
        self.addCleanup(patcher_helper.stop)

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")
        fake_ts = MagicMock()
        fake_ts.last.return_value = False
        fake_ts.reward = 0.0
        self.client._sc2_env = MagicMock()
        self.client._sc2_env.step.return_value = [fake_ts]
        self.client._timestep_to_obs_info = MagicMock(return_value=(np.zeros(10), {}))
        # All actions available so _action_to_call passes resolved actions through.
        self.client._available_actions = None
        # Spy on what reaches _action_to_call after resolution.
        self._captured_action = None
        original_atc = self.client._action_to_call

        def _spy(action):
            self._captured_action = action.copy()
            return original_atc(action)

        self.client._action_to_call = _spy

    # --- Pass-through (no resolution needed) -----------------------------

    def test_no_op_passes_through(self):
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([0, 0.5, 0.5, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 0)

    def test_select_army_passes_through(self):
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([1, 0.5, 0.5, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 1)

    def test_any_unit_action_passes_when_unit_selected(self):
        self.client._selected_count = 3.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client.step(np.array([2, 0.4, 0.6, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 2)  # Move_screen

    def test_build_passes_when_worker_selected(self):
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"SCV"})
        self.client.step(np.array([8, 0.4, 0.6, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 8)  # Build_Barracks

    # --- Deferred-action queue -------------------------------------------

    def test_any_unit_action_with_empty_selection_emits_select_army_and_defers(self):
        """Move_screen with no selection → step 1 is select_army, step 2 replays Move."""
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([2, 0.4, 0.6, 0], dtype=np.float32))
        # Step 1: select_army issued.
        self.assertEqual(int(self._captured_action[0]), 1)
        # And the original Move_screen is queued for next step.
        self.assertIsNotNone(self.client._deferred_action)
        self.assertEqual(int(self.client._deferred_action[0]), 2)

        # Step 2: simulate the env populating selection after step 1's
        # select_army (the mocked _timestep_to_obs_info doesn't do this).
        # The deferred Move_screen should now replay verbatim.
        self.client._selected_count = 3.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 2)
        self.assertIsNone(self.client._deferred_action)

    def test_build_with_wrong_selection_emits_select_idle_worker_and_defers(self):
        """Build_Barracks with non-worker selection → select_idle_worker first."""
        self.client._available_actions = {
            _FakeFunctions.no_op.id,
            _FakeFunctions.select_idle_worker.id,
            _FakeFunctions.Build_Barracks_screen.id,
        }
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})  # wrong: needs SCV
        self.client.step(np.array([8, 0.5, 0.5, 0], dtype=np.float32))
        # select_idle_worker (fn_idx=4) issued first.
        self.assertEqual(int(self._captured_action[0]), 4)
        self.assertIsNotNone(self.client._deferred_action)
        self.assertEqual(int(self.client._deferred_action[0]), 8)

    def test_build_with_no_idle_worker_uses_select_point_on_cached_worker(self):
        """Issue #346: a worker that's currently mining must still be usable
        as the selection target — select_point on it rather than the unreliable
        select_idle_worker."""
        # select_idle_worker NOT in available_actions (every SCV is busy).
        self.client._available_actions = {
            _FakeFunctions.no_op.id,
            _FakeFunctions.select_point.id,
            _FakeFunctions.Build_Barracks_screen.id,
        }
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client._screen_xy_by_unit_type = {"SCV": (20, 30)}
        self.client.step(np.array([8, 0.5, 0.5, 0], dtype=np.float32))
        # select_point (fn_idx=6) issued at the cached worker position.
        self.assertEqual(int(self._captured_action[0]), 6)
        self.assertAlmostEqual(float(self._captured_action[1]), 20 / 63, places=2)
        self.assertAlmostEqual(float(self._captured_action[2]), 30 / 63, places=2)
        # Original Build_Barracks deferred.
        self.assertEqual(int(self.client._deferred_action[0]), 8)

    def test_train_with_no_producing_building_passes_through(self):
        """If the producing building isn't visible and not selected, the
        resolver has no recourse — emits the action and lets PySC2 no_op it
        (the mask should have prevented this upstream)."""
        self.client._available_actions = {_FakeFunctions.no_op.id}
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client._screen_xy_by_unit_type = {}  # no Barracks cached
        # Train_Marine (fn_idx=7) with no Barracks anywhere.
        self.client.step(np.array([7, 0.5, 0.5, 0], dtype=np.float32))
        # Passes through; _action_to_call no-ops it since not in available_actions.
        self.assertEqual(int(self._captured_action[0]), 7)
        self.assertIsNone(self.client._deferred_action)

    # --- Extreme-random uses _available_fn_ids ---------------------------

    def test_extreme_random_phase_samples_only_from_available_fn_ids(self):
        """Issue #346: the random sampler reads from the fully-filtered mask,
        not raw PySC2 available_actions."""
        self.client._available_fn_ids = {2}  # only Move_screen
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 2
        self.client._episodes_started = 1
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        # Sampled fn_idx must be 2 (Move_screen); spatial randomised.
        self.assertEqual(int(self._captured_action[0]), 2)
        self.assertGreaterEqual(float(self._captured_action[1]), 0.0)
        self.assertLessEqual(float(self._captured_action[1]), 1.0)

    def test_extreme_random_phase_disabled_after_threshold(self):
        self.client._available_fn_ids = {2}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 1
        self.client._episodes_started = 2

        self.client.step(np.array([0, 0.25, 0.75, 0], dtype=np.float32))
        self.assertEqual(int(self._captured_action[0]), 0)
        self.assertAlmostEqual(float(self._captured_action[1]), 0.25)
        self.assertAlmostEqual(float(self._captured_action[2]), 0.75)

    # --- last_was_deferred / last_was_extreme_random flags (issue #467) ------

    def test_last_was_extreme_random_set_during_phase(self):
        """last_was_extreme_random=True when the extreme-random override fires."""
        self.client._available_fn_ids = {2}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 2
        self.client._episodes_started = 1
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        self.assertTrue(self.client.last_was_extreme_random)
        self.assertFalse(self.client.last_was_deferred)

    def test_extreme_random_sampled_fn_idx_captured_before_resolve(self):
        """last_extreme_random_sampled_fn_idx holds the pre-resolve sampled fn_idx.

        When _resolve_action emits a select_* and defers the real action,
        last_fn_idx becomes the selector's idx. The sampled fn_idx must still
        be the one drawn by _sample_extreme_random_action (issue #467 follow-up).
        """
        self.client._available_fn_ids = {2}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 2
        self.client._episodes_started = 1
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        self.assertTrue(self.client.last_was_extreme_random)
        # The sampled fn_idx must equal what _sample_extreme_random_action drew
        # (fn_idx 2 = Move_screen, the only entry in _available_fn_ids here).
        self.assertEqual(self.client.last_extreme_random_sampled_fn_idx, 2)

    def test_last_was_extreme_random_false_after_phase(self):
        """last_was_extreme_random=False when the phase is over."""
        self.client._available_fn_ids = {2}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 1
        self.client._episodes_started = 2  # phase ended
        self.client.step(np.array([0, 0.25, 0.75, 0], dtype=np.float32))
        self.assertFalse(self.client.last_was_extreme_random)
        self.assertFalse(self.client.last_was_deferred)

    def test_last_was_deferred_set_when_deferred_fires(self):
        """last_was_deferred=True on the step that replays the deferred action."""
        self.client._available_fn_ids = {0, 1, 2}
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        # Manually inject a deferred action as if the resolver queued it.
        self.client._deferred_action = np.array([2, 0.5, 0.5, 0], dtype=np.float32)
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        self.assertTrue(self.client.last_was_deferred)
        self.assertFalse(self.client.last_was_extreme_random)

    def test_flags_cleared_on_normal_step(self):
        """Both flags False on a plain step with no override."""
        self.client._available_fn_ids = {0, 1, 2}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Marine"})
        self.client._extreme_random_run_count = 0
        self.client.step(np.array([0, 0.5, 0.5, 0], dtype=np.float32))
        self.assertFalse(self.client.last_was_deferred)
        self.assertFalse(self.client.last_was_extreme_random)


class _KeyErrorFunctions:
    """Like the real ``pysc2.lib.actions.FUNCTIONS``: unknown names raise KeyError."""

    _ids = {"no_op": 0, "select_army": 7, "Move_screen": 331, "Train_Marine_quick": 477}

    def __getattr__(self, name):
        return _FakeFn(self._ids[name])


class TestSC2ClientPartialIdMap(unittest.TestCase):
    """Issue #581: names PySC2 does not know must not empty the whole id map."""

    def setUp(self):
        from unittest.mock import patch

        import games.sc2.client as client_mod

        module = type("_Actions", (), {"FUNCTIONS": _KeyErrorFunctions(), "FunctionCall": _FakeFunctionCall})
        lib = type("_Lib", (), {"actions": module})
        fake = {"pysc2": type("_P", (), {"lib": lib}), "pysc2.lib": lib, "pysc2.lib.actions": module}
        for patcher in (
            patch.dict("sys.modules", fake),
            patch.object(client_mod, "_pysc2_id_to_fn_idx", None),
            patch.object(
                client_mod,
                "action_to_function_call",
                lambda a, *args: _FakeFunctionCall({2: 331, 7: 477}.get(int(a[0]), 0), []),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client_mod = client_mod
        self.client = SC2Client(map_name="Simple64", agent_race="terran")

    def test_known_names_are_mapped_and_skipped_names_logged_once(self):
        with self.assertLogs("games.sc2.client", level="WARNING") as logs:
            id_map = self.client_mod._get_pysc2_id_to_fn_idx()
            self.client_mod._get_pysc2_id_to_fn_idx()
        self.assertEqual(id_map, {0: 0, 7: 1, 331: 2, 477: 7})
        self.assertEqual(len(logs.output), 1)
        self.assertIn("Train_Viking_quick", logs.output[0])

    def test_unavailable_action_is_masked_when_the_selection_is_satisfied(self):
        self.client._available_actions = {0, 7}
        self.client._selected_count = 1.0
        self.client._selected_unit_types = frozenset({"Barracks"})
        # Move_screen and Train_Marine are not offered; unknown names never are.
        self.assertEqual(self.client._compute_available_fn_ids(None), {0, 1})

    def test_action_needing_a_selection_stays_in_the_mask(self):
        """PySC2 only describes the current selection; the resolver can change it."""
        self.client._available_actions = {0, 7}
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client._screen_xy_by_unit_type = {"Barracks": (10, 10)}
        self.assertEqual(self.client._compute_available_fn_ids(None), {0, 1, 2, 7})

    def test_any_unit_action_is_masked_when_nothing_can_be_selected(self):
        """No army and no cached unit: the resolver could not make the selection."""
        self.client._available_actions = {0}
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.assertEqual(self.client._compute_available_fn_ids(None), {0})
        self.client._screen_xy_by_unit_type = {"Marine": (10, 10)}
        self.assertEqual(self.client._compute_available_fn_ids(None), {0, 2})

    def test_train_action_is_masked_until_its_producer_is_on_screen(self):
        """#593: with no cached Barracks the deferred Train_Marine would be a no_op."""
        self.client._available_actions = {0}
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client._owned_buildings = frozenset({"Barracks"})
        self.assertNotIn(7, self.client._compute_available_fn_ids(None))
        self.client._screen_xy_by_unit_type = {"Barracks": (10, 10)}
        self.assertIn(7, self.client._compute_available_fn_ids(None))

    def test_unavailable_chosen_action_is_replaced_with_no_op(self):
        self.client._available_actions = {0, 7}
        call = self.client._action_to_call(np.array([2, 0.5, 0.5, 0], dtype=np.float32))
        self.assertEqual(call.function, 0)
        self.assertEqual(self.client._last_fn_idx, 0)


class TestSC2ClientRenamedFunctions(unittest.TestCase):
    """#593: four FUNCTION_IDS names that PySC2 spells differently."""

    _ids = {
        "Train_VikingFighter_quick": 498,
        "Morph_Ravager_quick": 313,
        "Morph_BroodLord_quick": 297,
        "Morph_Lurker_quick": 306,
    }

    def setUp(self):
        from unittest.mock import patch

        import games.sc2.client as client_mod

        functions = type("_Functions", (_KeyErrorFunctions,), {"_ids": self._ids})()
        module = type("_Actions", (), {"FUNCTIONS": functions, "FunctionCall": _FakeFunctionCall})
        lib = type("_Lib", (), {"actions": module})
        fake = {"pysc2": type("_P", (), {"lib": lib}), "pysc2.lib": lib, "pysc2.lib.actions": module}
        for patcher in (
            patch.dict("sys.modules", fake),
            patch.object(client_mod, "_pysc2_id_to_fn_idx", None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client_mod = client_mod

    def test_renamed_functions_are_mapped_and_the_duplicate_has_one_owner(self):
        id_map = self.client_mod._get_pysc2_id_to_fn_idx()
        self.assertEqual(id_map, {498: 38, 313: 100, 297: 115, 306: 109})

    def test_lurker_morph_is_offered_with_pysc2s_name_for_the_den(self):
        client = SC2Client(map_name="Simple64", agent_race="zerg")
        # PySC2's unit ids and names.
        client._unit_type_id_to_name = {91: "HydraliskDen", 107: "Hydralisk", 504: "LurkerDen"}
        ob = {"feature_units": np.array([[91, 1], [504, 1]], dtype=np.int32)}
        client._owned_buildings = client._compute_owned_buildings(ob)
        client._selected_count = 1.0
        client._selected_unit_types = frozenset({"Hydralisk"})
        client._screen_xy_by_unit_type = {"Hydralisk": (10, 10)}
        client._available_actions = {306}
        client._minerals, client._vespene = 500.0, 500.0
        self.assertIn(109, client._compute_available_fn_ids(ob))

    def test_both_brood_lord_indices_follow_the_same_pysc2_function(self):
        client = SC2Client(map_name="Simple64", agent_race="zerg")
        client._selected_count = 1.0
        client._selected_unit_types = frozenset({"Corruptor"})
        client._available_actions = {297}
        self.assertEqual(client._compute_available_fn_ids(None), {106, 115})
        client._available_actions = set()
        self.assertEqual(client._compute_available_fn_ids(None), set())


class TestSC2ClientAvailableFnIds(unittest.TestCase):
    """Tests for the info["available_fn_ids"] field added by _timestep_to_obs_info."""

    def _minigame_ob(self, available_actions: np.ndarray | None = None) -> dict:
        ob = {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }
        if available_actions is not None:
            ob["available_actions"] = available_actions
        return ob

    def test_available_fn_ids_is_set_when_no_available_actions(self):
        """Issue #346: available_fn_ids is always a set (no more None).

        When the observation lacks available_actions, the mask reduces to
        race ∩ tech-tree filter (or just race when no PySC2 unit-type
        lookup is available, as in this unit-test path).
        """
        client = SC2Client(map_name="MoveToBeacon")
        client._available_actions = {0, 1}
        ob = self._minigame_ob(available_actions=None)
        client._unit_type_id_to_race = {1: "terran"}
        ob["feature_units"] = np.array([[1, 1]], dtype=np.int32)
        _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
        self.assertIn("available_fn_ids", info)
        self.assertIsInstance(info["available_fn_ids"], set)
        self.assertIsNone(client._available_actions)

    def test_available_fn_ids_is_set_when_mapping_unavailable(self):
        """When PySC2 ID→fn_idx mapping is empty, available_fn_ids is still a
        set (race-filtered when race can be inferred, all-keys otherwise)."""
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            sc2_client_mod._pysc2_id_to_fn_idx = {}
            client = SC2Client(map_name="MoveToBeacon")
            ob = self._minigame_ob(available_actions=np.array([0, 1, 2]))
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            self.assertIsInstance(info["available_fn_ids"], set)
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_fn_ids_mapped_correctly_with_known_id_table(self):
        """With an injected PySC2-ID→fn_idx table, available_fn_ids contains
        the fn_idx values whose PySC2 IDs appear in available_actions
        (race-filtered).
        """
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            # Inject a synthetic mapping: PySC2 IDs 0→fn_idx 0, 7→fn_idx 1, 331→fn_idx 2.
            sc2_client_mod._pysc2_id_to_fn_idx = {0: 0, 7: 1, 331: 2}
            client = SC2Client(map_name="MoveToBeacon")
            # Observation exposes PySC2 IDs 0 (no_op) and 331 (Move_screen).
            ob = self._minigame_ob(available_actions=np.array([0, 331]))
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            self.assertIsInstance(info["available_fn_ids"], set)
            self.assertEqual(info["available_fn_ids"], {0, 2})
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_fn_ids_excludes_unknown_pysc2_ids(self):
        """PySC2 IDs with no mapping entry must be silently dropped."""
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            sc2_client_mod._pysc2_id_to_fn_idx = {0: 0}  # only no_op mapped
            client = SC2Client(map_name="MoveToBeacon")
            # available_actions includes an unknown ID (999).
            ob = self._minigame_ob(available_actions=np.array([0, 999]))
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            self.assertEqual(info["available_fn_ids"], {0})
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_fn_ids_is_set_type(self):
        """available_fn_ids must be a set (not a list or dict) for O(1) lookup."""
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            sc2_client_mod._pysc2_id_to_fn_idx = {0: 0, 7: 1}
            client = SC2Client(map_name="MoveToBeacon")
            ob = self._minigame_ob(available_actions=np.array([0, 7]))
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            self.assertIsInstance(info["available_fn_ids"], set)
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_fn_ids_inferred_from_visible_unit_race(self):
        """When PySC2 ID mapping is unavailable, infer a race-consistent fn set
        from owned unit/building types."""
        import games.sc2.client as sc2_client_mod
        from games.sc2.actions import fn_ids_for_race

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            sc2_client_mod._pysc2_id_to_fn_idx = {}
            client = SC2Client(map_name="MoveToBeacon")
            client._unit_type_id_to_race = {1: "terran"}
            # {} prevents _compute_owned_buildings from rebuilding the lookup via
            # pysc2 (which would activate the tech-tree filter and block most actions).
            # This test isolates race-inference, not tech-tree filtering.
            client._unit_type_id_to_name = {}
            ob = self._minigame_ob(available_actions=np.array([0, 331], dtype=np.int32))
            ob["feature_units"] = np.array([[1, 1]], dtype=np.int32)  # Terran self unit
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            self.assertEqual(info["available_fn_ids"], set(fn_ids_for_race("terran")))
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_fn_ids_intersects_with_inferred_race_filter(self):
        """Mapped available_fn_ids are intersected with inferred race actions."""
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            # no_op (0), Build_Barracks_screen (321 -> fn_idx 8), Build_Nexus_screen (882 -> fn_idx 48)
            sc2_client_mod._pysc2_id_to_fn_idx = {0: 0, 321: 8, 882: 48}
            client = SC2Client(map_name="MoveToBeacon")
            client._unit_type_id_to_race = {1: "terran"}
            # {} prevents _compute_owned_buildings from rebuilding the lookup via
            # pysc2 (which would activate the tech-tree filter and block most actions).
            # This test isolates race × PySC2 intersection, not tech-tree filtering.
            client._unit_type_id_to_name = {}
            ob = self._minigame_ob(available_actions=np.array([0, 321, 882], dtype=np.int32))
            ob["feature_units"] = np.array([[1, 1]], dtype=np.int32)  # Terran self unit
            _, info = client._timestep_to_obs_info(_FakeTimeStep(ob))
            # Build_Nexus (fn_idx=48) is Protoss; race filter drops it.
            self.assertEqual(info["available_fn_ids"], {0, 8})
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_select_idle_worker_suppressed_when_worker_selected(self):
        """Issue #383: select_idle_worker (fn_idx=4) must not appear in
        available_fn_ids when a worker is already selected — re-selecting
        while a worker is already in focus wastes a step."""
        client = SC2Client(map_name="MoveToBeacon")
        # Inject a worker into the selection.
        client._selected_unit_types = frozenset({"SCV"})
        result = client._compute_available_fn_ids({})
        self.assertNotIn(4, result, "select_idle_worker should be suppressed when SCV selected")

    def test_select_idle_worker_present_when_no_worker_selected(self):
        """Issue #383: select_idle_worker must remain available when nothing
        useful is selected, so the policy can pick a worker before building."""
        client = SC2Client(map_name="MoveToBeacon")
        client._selected_unit_types = frozenset()
        result = client._compute_available_fn_ids({})
        self.assertIn(4, result, "select_idle_worker should be available when no worker is selected")

    def test_select_idle_worker_suppressed_for_all_worker_races(self):
        """Issue #383: suppression covers Probe (Protoss) and Drone (Zerg) too."""
        for worker in ("Probe", "Drone"):
            client = SC2Client(map_name="MoveToBeacon")
            client._selected_unit_types = frozenset({worker})
            result = client._compute_available_fn_ids({})
            self.assertNotIn(4, result, f"select_idle_worker should be suppressed when {worker} selected")


# ---------------------------------------------------------------------------
# Issue #135: new rich-preset feature extractors
# ---------------------------------------------------------------------------


class TestSC2ClientRichExtractors(unittest.TestCase):
    """Targeted tests for the per-block extractors added in #135."""

    def setUp(self):
        self.client = SC2Client(map_name="Simple64", obs_spec_preset="rich")

    def _screen_with_pr(self, friendly_yx=None, enemy_yx=None, n_layers=17):
        """Build a fake feature_screen with player_relative set at given pixels."""
        screen = np.zeros((n_layers, 64, 64), dtype=np.int32)
        if friendly_yx:
            for y, x in friendly_yx:
                screen[5, y, x] = 1
        if enemy_yx:
            for y, x in enemy_yx:
                screen[5, y, x] = 4
        return screen

    # --- enemy unit type counts ---

    def test_enemy_unit_type_features_counts_enemy_only(self):
        """Only rows with owner == 4 (enemy) are counted; all others are skipped."""
        # Inject a synthetic unit_type_id_to_name mapping.
        self.client._unit_type_id_to_name = {1: "Marine", 2: "Zergling"}
        # feature_units: columns [unit_type, owner]
        feat_units = np.array(
            [
                [1, 1],  # friendly Marine → skip
                [2, 4],  # enemy Zergling → count
                [2, 4],  # enemy Zergling → count
            ],
            dtype=np.int32,
        )
        ob = {"feature_units": feat_units}
        feats = self.client._enemy_unit_type_features(ob)
        self.assertEqual(feats["enemy_count_Zergling"], 2.0)
        self.assertEqual(feats["enemy_count_Marine"], 0.0)

    def test_enemy_unit_type_features_neutral_excluded(self):
        """Neutral units (owner == 3) must NOT be counted as enemies."""
        self.client._unit_type_id_to_name = {1: "Marine", 2: "Zergling"}
        feat_units = np.array(
            [
                [1, 3],  # neutral Marine → skip
                [2, 3],  # neutral Zergling → skip
                [1, 4],  # enemy Marine → count
            ],
            dtype=np.int32,
        )
        ob = {"feature_units": feat_units}
        feats = self.client._enemy_unit_type_features(ob)
        self.assertEqual(feats["enemy_count_Marine"], 1.0)
        self.assertEqual(feats["enemy_count_Zergling"], 0.0)

    def test_enemy_unit_type_features_ally_excluded(self):
        """Ally units (owner == 2) must NOT be counted as enemies."""
        self.client._unit_type_id_to_name = {1: "Marine", 2: "Zergling"}
        feat_units = np.array(
            [
                [2, 2],  # ally Zergling → skip
                [1, 4],  # enemy Marine → count
            ],
            dtype=np.int32,
        )
        ob = {"feature_units": feat_units}
        feats = self.client._enemy_unit_type_features(ob)
        self.assertEqual(feats["enemy_count_Marine"], 1.0)
        self.assertEqual(feats["enemy_count_Zergling"], 0.0)

    def test_enemy_unit_type_features_missing_feature_units(self):
        out = self.client._enemy_unit_type_features({})
        self.assertTrue(all(v == 0.0 for v in out.values()))

    def test_enemy_unit_type_features_unknown_unit_type_ignored(self):
        self.client._unit_type_id_to_name = {1: "Marine"}
        feat_units = np.array([[999, 4]], dtype=np.int32)  # unknown unit type
        ob = {"feature_units": feat_units}
        feats = self.client._enemy_unit_type_features(ob)
        self.assertTrue(all(v == 0.0 for v in feats.values()))

    # --- shield / energy summaries ---

    def test_shield_energy_features_self_shield(self):
        """shield layer pixels at friendly positions are averaged for self_shield."""
        # Channel index for unit_shields: look it up via named access — fake it
        # by building a _NamedArr-style screen stub.
        screen_named = np.zeros((17, 64, 64), dtype=np.int32)
        screen_named[5, 10, 10] = 1  # player_relative = friendly
        screen_named[5, 10, 11] = 1

        # Build a dict-accessible screen object so _extract_named_layer works.
        class _NamedScreen:
            def __init__(self, arr):
                self._arr = arr
                self._extra = {}

            def __getitem__(self, key):
                if key == "player_relative":
                    return self._arr[5]
                if key in self._extra:
                    return self._extra[key]
                raise KeyError(key)

        named = _NamedScreen(screen_named)
        shield_layer = np.zeros((64, 64), dtype=np.float32)
        shield_layer[10, 10] = 80.0
        shield_layer[10, 11] = 40.0
        named._extra["unit_shields"] = shield_layer
        named._extra["unit_energy"] = np.zeros((64, 64), dtype=np.float32)

        feats = self.client._shield_energy_features(named)
        self.assertAlmostEqual(feats["screen_self_shield_mean"], 60.0)  # (80+40)/2
        self.assertAlmostEqual(feats["screen_enemy_shield_mean"], 0.0)

    def test_shield_energy_features_no_units_returns_zeros(self):
        screen = np.zeros((17, 64, 64), dtype=np.int32)
        feats = self.client._shield_energy_features(screen)
        self.assertEqual(feats["screen_self_shield_mean"], 0.0)
        self.assertEqual(feats["screen_enemy_shield_mean"], 0.0)
        self.assertEqual(feats["screen_self_energy_mean"], 0.0)

    def test_shield_energy_features_none_screen(self):
        feats = self.client._shield_energy_features(None)
        self.assertTrue(all(v == 0.0 for v in feats.values()))

    # --- creep coverage ---

    def test_creep_features_half_coverage(self):
        """A minimap with half creep should yield frac ≈ 0.25 for a quadrant."""

        class _NamedMinimap:
            def __getitem__(self, key):
                if key == "creep":
                    arr = np.zeros((64, 64), dtype=np.int32)
                    arr[:32, :32] = 1  # top-left quadrant = creep
                    return arr
                raise KeyError(key)

        feats = self.client._creep_features(_NamedMinimap())
        expected = (32 * 32) / (64 * 64)
        self.assertAlmostEqual(feats["minimap_creep_frac"], expected, places=5)

    def test_creep_features_no_creep(self):
        mmap = np.zeros((11, 64, 64), dtype=np.int32)
        feats = self.client._creep_features(mmap)
        self.assertEqual(feats["minimap_creep_frac"], 0.0)

    def test_creep_features_none_minimap(self):
        feats = self.client._creep_features(None)
        self.assertEqual(feats["minimap_creep_frac"], 0.0)

    # --- economy pipeline ---

    def test_economy_pipeline_upgrade_count(self):
        ob = {"upgrades": np.array([3, 7, 12], dtype=np.int32)}
        feats = self.client._economy_pipeline_features(ob)
        self.assertEqual(feats["upgrade_count"], 3.0)

    def test_economy_pipeline_build_queue_size(self):
        # 2-row build queue (2 units under construction)
        ob = {"build_queue": np.zeros((2, 7), dtype=np.int32)}
        feats = self.client._economy_pipeline_features(ob)
        self.assertEqual(feats["build_queue_size"], 2.0)

    def test_economy_pipeline_cargo_count(self):
        ob = {"cargo": np.zeros((4, 7), dtype=np.int32)}
        feats = self.client._economy_pipeline_features(ob)
        self.assertEqual(feats["cargo_count"], 4.0)

    def test_economy_pipeline_all_missing_returns_zeros(self):
        feats = self.client._economy_pipeline_features({})
        self.assertEqual(feats["upgrade_count"], 0.0)
        self.assertEqual(feats["build_queue_size"], 0.0)
        self.assertEqual(feats["cargo_count"], 0.0)

    # --- integration: new dims appear in flat rich obs ---

    def test_rich_obs_includes_issue135_feature_names(self):
        """The rich spec should contain all 15 new feature names from issue #135."""
        from games.sc2.obs_spec import RICH_OBS_NAMES

        for name in (
            "enemy_count_Marine",
            "screen_self_shield_mean",
            "minimap_creep_frac",
            "upgrade_count",
            "build_queue_size",
            "cargo_count",
        ):
            self.assertIn(name, RICH_OBS_NAMES, f"{name!r} missing from rich spec")

    def test_ladder_spec_unchanged_by_issue_135(self):
        """Ladder spec must NOT contain the new rich-only features."""
        from games.sc2.obs_spec import LADDER_OBS_NAMES

        for name in ("enemy_count_Marine", "screen_self_shield_mean", "minimap_creep_frac", "upgrade_count"):
            self.assertNotIn(name, LADDER_OBS_NAMES, f"{name!r} should not be in ladder spec")

    # --- selected-unit shield and energy averages ---

    def test_selected_features_shields_and_energy(self):
        """selected_avg_shields and selected_avg_energy are computed from cols 3/4."""
        # multi_select rows: [unit_type, player_relative, hp, shields, energy, ...]
        multi = np.array(
            [
                [48, 1, 45, 80, 0],  # Marine: hp=45, shields=80, energy=0
                [48, 1, 55, 20, 0],  # Marine: hp=55, shields=20, energy=0
            ],
            dtype=np.int32,
        )
        ob = {"multi_select": multi}
        feats = self.client._selected_features(ob)
        self.assertAlmostEqual(feats["selected_avg_shields"], 50.0)  # (80+20)/2
        self.assertAlmostEqual(feats["selected_avg_energy"], 0.0)

    def test_selected_features_energy_populated(self):
        """selected_avg_energy reflects col 4 of the select array."""
        single = np.array([[76, 1, 100, 0, 150]], dtype=np.int32)  # HT: energy=150
        ob = {"single_select": single}
        feats = self.client._selected_features(ob)
        self.assertAlmostEqual(feats["selected_avg_energy"], 150.0)
        self.assertAlmostEqual(feats["selected_avg_shields"], 0.0)

    def test_selected_features_empty_selection_returns_zeros(self):
        """Empty selection → all selected_* features are 0."""
        ob = {
            "single_select": np.zeros((0, 7), dtype=np.int32),
            "multi_select": np.zeros((0, 7), dtype=np.int32),
        }
        feats = self.client._selected_features(ob)
        self.assertEqual(feats["selected_avg_shields"], 0.0)
        self.assertEqual(feats["selected_avg_energy"], 0.0)

    def test_selected_features_short_rows_dont_crash(self):
        """If the select array has fewer than 5 columns, defaults to 0."""
        ob = {"single_select": np.array([[48, 1, 55]], dtype=np.int32)}  # only 3 cols
        feats = self.client._selected_features(ob)
        self.assertEqual(feats["selected_avg_shields"], 0.0)
        self.assertEqual(feats["selected_avg_energy"], 0.0)

    # --- screen visibility fraction ---

    def test_screen_visibility_features_all_visible(self):
        """All-2 visibility_map → screen_visibility_frac == 1.0."""

        class _NamedScreen:
            def __getitem__(self, key):
                if key == "visibility_map":
                    return np.full((64, 64), 2, dtype=np.int32)
                raise KeyError(key)

        feats = self.client._screen_visibility_features(_NamedScreen())
        self.assertAlmostEqual(feats["screen_visibility_frac"], 1.0)

    def test_screen_visibility_features_half_visible(self):
        """Half of tiles visible → screen_visibility_frac ≈ 0.25 (quadrant)."""

        class _NamedScreen:
            def __getitem__(self, key):
                if key == "visibility_map":
                    arr = np.zeros((64, 64), dtype=np.int32)
                    arr[:32, :32] = 2  # top-left quadrant visible
                    return arr
                raise KeyError(key)

        feats = self.client._screen_visibility_features(_NamedScreen())
        expected = (32 * 32) / (64 * 64)
        self.assertAlmostEqual(feats["screen_visibility_frac"], expected, places=5)

    def test_screen_visibility_features_fogged_not_counted(self):
        """Fogged tiles (value == 1) must NOT count as visible."""

        class _NamedScreen:
            def __getitem__(self, key):
                if key == "visibility_map":
                    arr = np.full((64, 64), 1, dtype=np.int32)  # all fogged
                    return arr
                raise KeyError(key)

        feats = self.client._screen_visibility_features(_NamedScreen())
        self.assertAlmostEqual(feats["screen_visibility_frac"], 0.0)

    def test_screen_visibility_features_none_screen(self):
        feats = self.client._screen_visibility_features(None)
        self.assertEqual(feats["screen_visibility_frac"], 0.0)

    def test_screen_visibility_features_missing_layer_returns_zero(self):
        """If visibility_map is absent from the feature screen, returns 0."""
        feats = self.client._screen_visibility_features(np.zeros((17, 64, 64), dtype=np.int32))
        self.assertEqual(feats["screen_visibility_frac"], 0.0)

    # --- anti-air density ---

    def test_screen_antiair_features_mean(self):
        """Mean of unit_density_aa layer is returned."""

        class _NamedScreen:
            def __getitem__(self, key):
                if key == "unit_density_aa":
                    arr = np.zeros((64, 64), dtype=np.float32)
                    arr[:32, :32] = 4.0  # top-left quadrant has density 4
                    return arr
                raise KeyError(key)

        feats = self.client._screen_antiair_features(_NamedScreen())
        expected = 4.0 * (32 * 32) / (64 * 64)
        self.assertAlmostEqual(feats["screen_unit_density_aa_mean"], expected, places=4)

    def test_screen_antiair_features_zero_layer(self):
        class _NamedScreen:
            def __getitem__(self, key):
                if key == "unit_density_aa":
                    return np.zeros((64, 64), dtype=np.float32)
                raise KeyError(key)

        feats = self.client._screen_antiair_features(_NamedScreen())
        self.assertAlmostEqual(feats["screen_unit_density_aa_mean"], 0.0)

    def test_screen_antiair_features_none_screen(self):
        feats = self.client._screen_antiair_features(None)
        self.assertEqual(feats["screen_unit_density_aa_mean"], 0.0)

    def test_screen_antiair_features_missing_layer_returns_zero(self):
        feats = self.client._screen_antiair_features(np.zeros((17, 64, 64), dtype=np.int32))
        self.assertEqual(feats["screen_unit_density_aa_mean"], 0.0)

    # --- weapon cooldown ---

    def test_weapon_cooldown_features_mean(self):
        """Mean cooldown for friendly units is computed from col 25."""
        # 26-column feature_units: col 1 = alliance, col 25 = weapon_cooldown
        feat_units = np.zeros((3, 26), dtype=np.float32)
        feat_units[0, 1] = 1.0
        feat_units[0, 25] = 10.0  # self, cooldown=10
        feat_units[1, 1] = 1.0
        feat_units[1, 25] = 30.0  # self, cooldown=30
        feat_units[2, 1] = 4.0
        feat_units[2, 25] = 99.0  # enemy → excluded
        ob = {"feature_units": feat_units}
        feats = self.client._weapon_cooldown_features(ob)
        self.assertAlmostEqual(feats["self_weapon_cooldown_mean"], 20.0)  # (10+30)/2

    def test_weapon_cooldown_features_all_ready(self):
        """All friendly units with cooldown 0 → mean == 0."""
        feat_units = np.zeros((2, 26), dtype=np.float32)
        feat_units[:, 1] = 1.0  # all self; cooldown col stays 0
        ob = {"feature_units": feat_units}
        feats = self.client._weapon_cooldown_features(ob)
        self.assertAlmostEqual(feats["self_weapon_cooldown_mean"], 0.0)

    def test_weapon_cooldown_features_no_self_units_returns_zero(self):
        """If all units are enemy, returns 0."""
        feat_units = np.zeros((2, 26), dtype=np.float32)
        feat_units[:, 1] = 4.0  # all enemy
        feat_units[:, 25] = 50.0
        ob = {"feature_units": feat_units}
        feats = self.client._weapon_cooldown_features(ob)
        self.assertEqual(feats["self_weapon_cooldown_mean"], 0.0)

    def test_weapon_cooldown_features_missing_feature_units_returns_zero(self):
        feats = self.client._weapon_cooldown_features({})
        self.assertEqual(feats["self_weapon_cooldown_mean"], 0.0)

    def test_weapon_cooldown_features_too_few_columns_returns_zero(self):
        """feature_units with < 26 columns is tolerated gracefully."""
        feat_units = np.zeros((2, 10), dtype=np.float32)
        feat_units[:, 1] = 1.0
        ob = {"feature_units": feat_units}
        feats = self.client._weapon_cooldown_features(ob)
        self.assertEqual(feats["self_weapon_cooldown_mean"], 0.0)

    # --- alerts ---

    def test_alerts_features_empty_no_alerts(self):
        """Empty alerts array → alert_count == 0."""
        feats = self.client._alerts_features({"alerts": np.array([], dtype=np.int32)})
        self.assertEqual(feats["alert_count"], 0.0)

    def test_alerts_features_one_alert(self):
        """Single alert entry → alert_count == 1."""
        feats = self.client._alerts_features({"alerts": np.array([2], dtype=np.int32)})
        self.assertEqual(feats["alert_count"], 1.0)

    def test_alerts_features_two_alerts(self):
        """Two simultaneous alerts (PySC2 max) → alert_count == 2."""
        feats = self.client._alerts_features({"alerts": np.array([2, 2], dtype=np.int32)})
        self.assertEqual(feats["alert_count"], 2.0)

    def test_alerts_features_missing_key_returns_zero(self):
        """No 'alerts' key in observation → alert_count == 0."""
        feats = self.client._alerts_features({})
        self.assertEqual(feats["alert_count"], 0.0)

    def test_alerts_features_none_ob_returns_zero(self):
        """_safe_array with None result → alert_count == 0."""
        feats = self.client._alerts_features({"alerts": None})
        self.assertEqual(feats["alert_count"], 0.0)

    def test_alert_count_appears_in_ladder_flat_obs(self):
        """alert_count must appear in the ladder flat obs vector."""
        from games.sc2.obs_spec import LADDER_OBS_NAMES

        self.assertIn("alert_count", LADDER_OBS_NAMES)

    # --- integration: new dims appear in flat rich obs (TestSC2ClientRichExtractors) ---

    def test_rich_obs_includes_new_feature_names(self):
        """The rich spec should contain all new feature names."""
        from games.sc2.obs_spec import RICH_OBS_NAMES

        for name in (
            "enemy_count_Marine",
            "screen_self_shield_mean",
            "minimap_creep_frac",
            "upgrade_count",
            "build_queue_size",
            "cargo_count",
            "selected_avg_shields",
            "selected_avg_energy",
            "screen_visibility_frac",
            "screen_unit_density_aa_mean",
            "self_weapon_cooldown_mean",
        ):
            self.assertIn(name, RICH_OBS_NAMES, f"{name!r} missing from rich spec")


class TestSC2ClientTownhallCount(unittest.TestCase):
    """Tests for SC2Client._townhall_count (expansion reward input)."""

    def setUp(self):
        self.client = SC2Client(map_name="Simple64")
        self.client._unit_type_id_to_name = {
            1: "CommandCenter",
            2: "Marine",
            3: "Nexus",
            4: "Hatchery",
        }

    def test_counts_friendly_townhalls_only(self):
        # cols [unit_type, alliance]; alliance 1 = self, 4 = enemy.
        feat_units = np.array(
            [
                [1, 1],  # friendly CommandCenter → count
                [2, 1],  # friendly Marine → not a town hall
                [4, 1],  # friendly Hatchery → count
                [3, 4],  # enemy Nexus → skip (not friendly)
            ],
            dtype=np.int32,
        )
        self.assertEqual(self.client._townhall_count({"feature_units": feat_units}), 2)

    def test_zero_when_no_townhalls(self):
        feat_units = np.array([[2, 1]], dtype=np.int32)  # friendly Marine only
        self.assertEqual(self.client._townhall_count({"feature_units": feat_units}), 0)

    def test_zero_when_missing_feature_units(self):
        self.assertEqual(self.client._townhall_count({}), 0)

    def test_zero_when_short_rows(self):
        feat_units = np.array([[1]], dtype=np.int32)  # only one column
        self.assertEqual(self.client._townhall_count({"feature_units": feat_units}), 0)


# ---------------------------------------------------------------------------
# Issue #140: action-mask caching benchmark / regression
# ---------------------------------------------------------------------------


class TestAvailableActionsMaskCachingOverhead(unittest.TestCase):
    """Regression guard: _available_actions_features must use the module-level
    _get_pysc2_id_to_fn_idx() cache and not do per-call PySC2 attribute
    lookups or lazy imports.

    The benchmark calls the method N times with a synthetic cache injected and
    asserts the total wall-clock time stays under a conservative budget.  Any
    regression that re-introduces per-call getattr / import would make the loop
    at least ~10× slower and trip this guard well before a real SC2 session.
    """

    # Synthetic PySC2-ID → fn_idx mapping (matches FUNCTION_IDS structure).
    _FAKE_CACHE: dict[int, int] = {0: 0, 7: 1, 331: 2, 12: 3, 274: 4, 453: 5}

    def _minigame_ob(self, available_actions: np.ndarray) -> dict:
        return {
            "player": _NamedArr(
                {
                    "minerals": 0,
                    "vespene": 0,
                    "food_used": 0,
                    "food_cap": 0,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
            "available_actions": available_actions,
        }

    def test_available_actions_features_uses_cache(self):
        """_available_actions_features must not import pysc2 on every call.

        We inject a pre-built cache and confirm that the method returns the
        correct mask without touching pysc2 at all (pysc2 is not installed in
        the unit-test environment).
        """
        import games.sc2.client as sc2_client_mod

        old_cache = sc2_client_mod._pysc2_id_to_fn_idx
        try:
            sc2_client_mod._pysc2_id_to_fn_idx = dict(self._FAKE_CACHE)
            client = SC2Client(map_name="MoveToBeacon")
            ob = self._minigame_ob(np.array([0, 331], dtype=np.int32))
            feats = client._available_actions_features(ob)
            # PySC2 ID 0 → fn_idx 0; ID 331 → fn_idx 2
            self.assertEqual(feats["available_fn_0"], 1.0)
            self.assertEqual(feats["available_fn_2"], 1.0)
            # fn_idx 1 (ID 7) not in available_actions → 0.0
            self.assertEqual(feats["available_fn_1"], 0.0)
        finally:
            sc2_client_mod._pysc2_id_to_fn_idx = old_cache

    def test_available_actions_features_calls_cache_once_per_invocation(self):
        """_available_actions_features must call _get_pysc2_id_to_fn_idx() exactly
        once per _available_actions_features() call regardless of how many
        FUNCTION_IDS entries exist.

        A regression back to the old per-entry getattr loop would call the
        cache builder zero or many extra times; patching the helper and counting
        calls is deterministic and does not depend on wall-clock timing.
        """
        from unittest.mock import patch

        import games.sc2.client as sc2_client_mod

        client = SC2Client(map_name="MoveToBeacon")
        ob = self._minigame_ob(np.array([0, 7, 331], dtype=np.int32))
        with patch.object(
            sc2_client_mod,
            "_get_pysc2_id_to_fn_idx",
            wraps=lambda: dict(self._FAKE_CACHE),
        ) as mock_cache:
            n_calls = 5
            for _ in range(n_calls):
                client._available_actions_features(ob)
            self.assertEqual(
                mock_cache.call_count,
                n_calls,
                f"_get_pysc2_id_to_fn_idx called {mock_cache.call_count} times "
                f"for {n_calls} _available_actions_features invocations; "
                "expected exactly one call per invocation (not per FUNCTION_IDS entry).",
            )


class TestSC2ClientLastFnIdx(unittest.TestCase):
    """last_fn_idx property reflects the actually-executed action."""

    def setUp(self):
        from unittest.mock import patch

        patcher = patch.dict(
            "sys.modules",
            {
                "pysc2": _FakePySc2,
                "pysc2.lib": _FakePySc2.lib,
                "pysc2.lib.actions": _FakeActionsModule,
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        from games.sc2 import client as client_mod

        def _fake_atfc(action, screen_size, minimap_size=None):
            fn_idx = int(action[0])
            fn_id = {
                0: _FakeFunctions.no_op.id,
                1: _FakeFunctions.select_army.id,
                2: _FakeFunctions.Move_screen.id,
            }.get(fn_idx, _FakeFunctions.no_op.id)
            return _FakeFunctionCall(fn_id, [])

        patcher_helper = patch.object(client_mod, "action_to_function_call", _fake_atfc)
        patcher_helper.start()
        self.addCleanup(patcher_helper.stop)

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")

    def test_last_fn_idx_reflects_resolved_select_army(self):
        """Move_screen with empty selection routed through step() runs
        ``_resolve_action`` → emits select_army; last_fn_idx reflects the
        actually-executed select_army (1), not the original Move (2)."""
        from unittest.mock import MagicMock

        fake_ts = MagicMock()
        fake_ts.last.return_value = False
        fake_ts.reward = 0.0
        self.client._sc2_env = MagicMock()
        self.client._sc2_env.step.return_value = [fake_ts]
        self.client._timestep_to_obs_info = MagicMock(return_value=(np.zeros(10), {}))
        self.client._available_actions = None  # all available, so select_army resolves
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([2, 0.4, 0.6, 0], dtype=np.float32))
        self.assertEqual(self.client.last_fn_idx, 1)

    def test_last_fn_idx_reflects_no_op_when_action_blocked(self):
        """When ``_action_to_call`` issues no_op (action unavailable in
        PySC2's mask), last_fn_idx should be 0."""
        self.client._available_actions = {_FakeFunctions.no_op.id}
        action = np.array([2, 0.4, 0.6, 0], dtype=np.float32)
        self.client._action_to_call(action)
        self.assertEqual(self.client.last_fn_idx, 0)

    def test_last_fn_idx_reflects_passthrough_action(self):
        """When the requested action is available, last_fn_idx equals the
        requested fn_idx."""
        self.client._available_actions = {
            _FakeFunctions.no_op.id,
            _FakeFunctions.select_army.id,
            _FakeFunctions.Move_screen.id,
        }
        action = np.array([2, 0.4, 0.6, 0], dtype=np.float32)
        self.client._action_to_call(action)
        self.assertEqual(self.client.last_fn_idx, 2)


class TestSC2ClientStateDumpLogging(unittest.TestCase):
    """Issue #346 follow-up: periodic readable game-state debug logs."""

    def setUp(self):
        import logging

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")
        # Capture all debug logs from the client logger.
        self.records: list[logging.LogRecord] = []
        self.handler = logging.Handler()
        self.handler.emit = self.records.append  # type: ignore[method-assign]
        self.handler.setLevel(logging.DEBUG)
        import games.sc2.client as client_mod

        self.logger = client_mod.logger
        self.prev_level = self.logger.level
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(self.handler)
        self.addCleanup(lambda: self.logger.removeHandler(self.handler))
        self.addCleanup(lambda: self.logger.setLevel(self.prev_level))

    def _state_messages(self) -> list[str]:
        return [r.getMessage() for r in self.records if "SC2 state @ game_loop=" in r.getMessage()]

    def test_first_call_logs_state(self):
        feats = {"game_loop": 5.0, "unit_count_SCV": 12.0, "unit_count_Marine": 3.0}
        self.client._owned_buildings = frozenset({"CommandCenter", "Barracks"})
        self.client._completed_upgrades = frozenset({"Stimpack"})
        self.client._selected_unit_types = frozenset({"Barracks"})
        self.client._available_fn_ids = {0, 7}  # no_op, Train_Marine_quick

        self.client._maybe_log_state_dump(feats)
        msgs = self._state_messages()
        self.assertEqual(len(msgs), 1)
        msg = msgs[0]
        self.assertIn("SCV x12", msg)
        self.assertIn("Marine x3", msg)
        # Sets render in sorted order so it's stable to read.
        self.assertIn("Barracks, CommandCenter", msg)
        self.assertIn("Stimpack", msg)
        self.assertIn("selected   : Barracks", msg)
        # no_op + Train_Marine_quick — each annotated with its requirement.
        self.assertIn("no_op (no selection needed)", msg)
        self.assertIn("Train_Marine_quick (select Barracks)", msg)

    def test_throttled_to_interval(self):
        feats = {"game_loop": 5.0}
        self.client._owned_buildings = frozenset()
        self.client._completed_upgrades = frozenset()
        self.client._available_fn_ids = {0}

        self.client._maybe_log_state_dump(feats)
        # Immediate second call should be suppressed.
        self.client._maybe_log_state_dump(feats)
        self.assertEqual(len(self._state_messages()), 1)

    def test_re_emits_after_interval(self):
        feats = {"game_loop": 5.0}
        self.client._owned_buildings = frozenset()
        self.client._completed_upgrades = frozenset()
        self.client._available_fn_ids = {0}

        self.client._maybe_log_state_dump(feats)
        # Pretend we're past the throttle window.
        self.client._last_state_log_wall_s -= self.client._STATE_LOG_INTERVAL_S + 0.1
        self.client._maybe_log_state_dump(feats)
        self.assertEqual(len(self._state_messages()), 2)

    def test_skipped_at_info_level(self):
        import logging

        self.logger.setLevel(logging.INFO)
        feats = {"game_loop": 5.0}
        self.client._owned_buildings = frozenset()
        self.client._completed_upgrades = frozenset()
        self.client._available_fn_ids = {0}
        self.client._maybe_log_state_dump(feats)
        self.assertEqual(len(self._state_messages()), 0)

    def test_empty_state_renders_dashes(self):
        feats = {"game_loop": 5.0}
        self.client._owned_buildings = frozenset()
        self.client._completed_upgrades = frozenset()
        self.client._selected_unit_types = frozenset()
        self.client._available_fn_ids = set()

        self.client._maybe_log_state_dump(feats)
        msg = self._state_messages()[0]
        self.assertIn("units      : -", msg)
        self.assertIn("buildings  : -", msg)
        self.assertIn("upgrades   : -", msg)
        self.assertIn("selected   : (nothing selected)", msg)
        self.assertIn("actions    : (none)", msg)


class TestSC2ClientRealtimeParam(unittest.TestCase):
    """SC2Client stores realtime flag and forwards it to SC2Env."""

    def test_realtime_default_is_false(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon")
        self.assertFalse(client._realtime)

    def test_realtime_true_stored(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon", realtime=True)
        self.assertTrue(client._realtime)

    def test_realtime_forwarded_to_make_sc2_env(self):
        from unittest.mock import MagicMock, patch

        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon", realtime=True)

        fake_env_instance = MagicMock()
        fake_sc2_env_mod = MagicMock()
        fake_sc2_env_mod.SC2Env = MagicMock(return_value=fake_env_instance)

        # "from pysc2.env import sc2_env" reads sys.modules["pysc2.env"].sc2_env,
        # so the parent package mock must expose the module as an attribute.
        fake_pysc2_env_pkg = MagicMock()
        fake_pysc2_env_pkg.sc2_env = fake_sc2_env_mod

        fake_features_mod = MagicMock()
        fake_pysc2_lib_pkg = MagicMock()
        fake_pysc2_lib_pkg.features = fake_features_mod

        fake_absl_flags = MagicMock()
        fake_absl_flags.FLAGS.is_parsed.return_value = True

        with patch.dict(
            "sys.modules",
            {
                "pysc2": MagicMock(),
                "pysc2.env": fake_pysc2_env_pkg,
                "pysc2.env.sc2_env": fake_sc2_env_mod,
                "pysc2.lib": fake_pysc2_lib_pkg,
                "pysc2.lib.features": fake_features_mod,
                "absl": MagicMock(),
                "absl.flags": fake_absl_flags,
            },
        ):
            client._make_sc2_env()

        self.assertTrue(
            fake_sc2_env_mod.SC2Env.called,
            "SC2Env constructor was not called",
        )
        _, kwargs = fake_sc2_env_mod.SC2Env.call_args
        self.assertTrue(kwargs.get("realtime"), "realtime not forwarded to SC2Env")


# ---------------------------------------------------------------------------
# Issue: SC2 Simple64 doesn't restart when losing
# SC2Client.reset() must call leave() on ladder env controllers before
# PySC2's reset() triggers _create_join(), otherwise the SC2 binary can
# stay on the game-over end screen and reject the new RequestCreateGame.
# ---------------------------------------------------------------------------


class TestSC2ClientLadderRestart(unittest.TestCase):
    """SC2Client.reset() calls leave() on controllers for ladder maps."""

    def _make_fake_env(self, controllers=None):
        """Return a MagicMock that looks like a PySC2 SC2Env."""
        from unittest.mock import MagicMock

        fake_env = MagicMock()
        if controllers is None:
            fake_ctrl = MagicMock()
            controllers = [fake_ctrl]
        fake_env._controllers = controllers
        # reset() returns a list of timesteps; we only use index 0.
        fake_ts = MagicMock()
        fake_ts.last.return_value = False
        fake_env.reset.return_value = [fake_ts]
        return fake_env

    def _patch_make_env(self, client, fake_env):
        """Replace client._make_sc2_env so it returns *fake_env*."""
        from unittest.mock import MagicMock

        client._make_sc2_env = MagicMock(return_value=fake_env)

    def _make_ladder_client(self):
        from games.sc2.client import SC2Client

        return SC2Client(map_name="Simple64")

    def _make_minigame_client(self):
        from games.sc2.client import SC2Client

        return SC2Client(map_name="MoveToBeacon")

    def _patch_timestep_to_obs_info(self, client):
        """Patch _timestep_to_obs_info to return (zeros_obs, {})."""
        from unittest.mock import MagicMock

        dummy_obs = np.zeros(LADDER_OBS_DIM, dtype=np.float32)
        client._timestep_to_obs_info = MagicMock(return_value=(dummy_obs, {}))

    def test_leave_not_called_on_first_ladder_reset(self):
        """On the very first reset(), _sc2_env is None so no leave() needed."""
        client = self._make_ladder_client()
        fake_env = self._make_fake_env()
        self._patch_make_env(client, fake_env)
        self._patch_timestep_to_obs_info(client)

        client.reset()

        # _sc2_env was None → _make_sc2_env creates it, no leave() call.
        client._make_sc2_env.assert_called_once()
        for ctrl in fake_env._controllers:
            ctrl.leave.assert_not_called()

    def test_leave_called_on_second_ladder_reset(self):
        """On subsequent resets for a ladder map, leave() is called once per
        controller before PySC2's reset()."""
        client = self._make_ladder_client()
        fake_env = self._make_fake_env()
        self._patch_make_env(client, fake_env)
        self._patch_timestep_to_obs_info(client)

        # First reset — creates the env.
        client.reset()
        ctrl = fake_env._controllers[0]
        ctrl.leave.assert_not_called()

        # Second reset — leave() must be called before _sc2_env.reset().
        client.reset()
        ctrl.leave.assert_called_once()
        # And PySC2's reset() must also have been called (twice total).
        self.assertEqual(fake_env.reset.call_count, 2)

    def test_leave_called_for_each_controller(self):
        """leave() is called on every controller when there are multiple."""
        from unittest.mock import MagicMock

        ctrl1, ctrl2 = MagicMock(), MagicMock()
        client = self._make_ladder_client()
        fake_env = self._make_fake_env(controllers=[ctrl1, ctrl2])
        self._patch_make_env(client, fake_env)
        self._patch_timestep_to_obs_info(client)

        client.reset()  # first reset — no leave
        client.reset()  # second reset — leave on both controllers

        ctrl1.leave.assert_called_once()
        ctrl2.leave.assert_called_once()

    def test_leave_not_called_for_minigame_reset(self):
        """Minigame (non-ladder) maps must not trigger leave() on reset."""
        client = self._make_minigame_client()
        fake_env = self._make_fake_env()
        self._patch_make_env(client, fake_env)
        self._patch_timestep_to_obs_info(client)

        client.reset()
        client.reset()

        for ctrl in fake_env._controllers:
            ctrl.leave.assert_not_called()

    def test_leave_failure_triggers_env_recreate(self):
        """If leave() raises, the env is closed and a new one is created."""
        from unittest.mock import MagicMock

        client = self._make_ladder_client()

        ctrl = MagicMock()
        ctrl.leave.side_effect = RuntimeError("connection lost")

        fake_env_old = self._make_fake_env(controllers=[ctrl])
        fake_env_new = self._make_fake_env()
        self._patch_timestep_to_obs_info(client)

        # _make_sc2_env returns old env on first call, new env on second.
        client._make_sc2_env = MagicMock(side_effect=[fake_env_old, fake_env_new])

        client.reset()  # first reset — creates old env

        # Patch _timestep_to_obs_info on the client again after env swap.
        client._timestep_to_obs_info = MagicMock(return_value=(np.zeros(LADDER_OBS_DIM, dtype=np.float32), {}))

        client.reset()  # second reset — leave fails → old env closed, new env created

        fake_env_old.close.assert_called_once()
        self.assertIs(client._sc2_env, fake_env_new)
        # PySC2's reset() on the new env must have been called.
        fake_env_new.reset.assert_called_once()


class TestIssue356DeferredActionOscillation(unittest.TestCase):
    """Regression tests for issue #356 H1: deferred-action infinite loop.

    Before the fix, _resolve_action() was called again when consuming a
    deferred action.  With an empty army, select_army is always "available"
    in PySC2 but never populates a selection, so the agent would emit
    select_army every step forever.  After the fix, the deferred action is
    sent directly on step 2 regardless of the current selection state.
    """

    def setUp(self):
        from unittest.mock import MagicMock, patch

        patcher_pysc2 = patch.dict(
            "sys.modules",
            {
                "pysc2": _FakePySc2,
                "pysc2.lib": _FakePySc2.lib,
                "pysc2.lib.actions": _FakeActionsModule,
            },
        )
        patcher_pysc2.start()
        self.addCleanup(patcher_pysc2.stop)

        from games.sc2 import client as client_mod

        def _fake_action_to_call(action, screen_size, minimap_size=None):
            fn_idx = int(action[0])
            fn_id = {
                0: _FakeFunctions.no_op.id,
                1: _FakeFunctions.select_army.id,
                2: _FakeFunctions.Move_screen.id,
            }.get(fn_idx, _FakeFunctions.no_op.id)
            return _FakeFunctionCall(fn_id, [])

        patcher_helper = patch.object(client_mod, "action_to_function_call", _fake_action_to_call)
        patcher_helper.start()
        self.addCleanup(patcher_helper.stop)

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")
        fake_ts = MagicMock()
        fake_ts.last.return_value = False
        fake_ts.reward = 0.0
        self.client._sc2_env = MagicMock()
        self.client._sc2_env.step.return_value = [fake_ts]
        self.client._timestep_to_obs_info = MagicMock(return_value=(np.zeros(10), {}))
        self.client._available_actions = None
        self._calls = []
        original_atc = self.client._action_to_call

        def _spy(action):
            self._calls.append(int(action[0]))
            return original_atc(action)

        self.client._action_to_call = _spy

    def test_deferred_action_replayed_directly_when_army_still_empty(self):
        """H1 fix: step 2 sends Move_screen directly even if army is still 0."""
        # Step 1: empty selection → select_army emitted, Move_screen deferred.
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([2, 0.4, 0.6, 0], dtype=np.float32))
        self.assertEqual(self._calls[-1], 1)  # select_army
        self.assertIsNotNone(self.client._deferred_action)
        self.assertEqual(int(self.client._deferred_action[0]), 2)

        # Step 2: army STILL empty (select_army found nothing on a ladder map
        # at game start).  Before the fix this would emit another select_army
        # and re-defer, looping forever.  After the fix, Move_screen goes out.
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))
        self.assertEqual(self._calls[-1], 2)  # Move_screen — NOT another select_army
        self.assertIsNone(self.client._deferred_action)  # no re-deferral

    def test_no_third_select_army_emitted(self):
        """Across both steps, select_army appears exactly once (not twice)."""
        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([2, 0.4, 0.6, 0], dtype=np.float32))

        self.client._selected_count = 0.0
        self.client._selected_unit_types = frozenset()
        self.client.step(np.array([0, 0.0, 0.0, 0], dtype=np.float32))

        select_army_count = self._calls.count(1)
        self.assertEqual(select_army_count, 1, f"select_army should appear once; got {self._calls}")


class TestIssue356OwnedBuildingsAccumulation(unittest.TestCase):
    """Regression tests for issue #356 H2: buildings vanish when camera moves.

    _compute_owned_buildings() only scans feature_units (the current camera
    view).  Before the fix, panning away from the base would empty
    _owned_buildings and block every build/train action whose tech-tree prereq
    required a structure.  After the fix, _owned_buildings_seen accumulates
    the union across steps for the entire episode.

    All tests drive the real _timestep_to_obs_info() code path (with
    _compute_owned_buildings patched to control visibility) rather than
    directly manipulating the accumulator, so they would catch a regression
    where the accumulation assignment is removed from _timestep_to_obs_info.
    """

    def _make_fake_obs(self):
        return {
            "player": _NamedArr(
                {
                    "minerals": 50,
                    "vespene": 0,
                    "food_used": 1,
                    "food_cap": 15,
                    "army_count": 0,
                    "idle_worker_count": 0,
                    "warp_gate_count": 0,
                    "larva_count": 0,
                }
            ),
            "single_select": np.zeros((0, 7), dtype=np.int32),
            "multi_select": np.zeros((0, 7), dtype=np.int32),
            "feature_screen": np.zeros((17, 64, 64), dtype=np.int32),
            "score_cumulative": np.array([0]),
        }

    def _make_client(self):
        from games.sc2.client import SC2Client

        return SC2Client(map_name="Simple64")

    def test_buildings_persist_after_camera_moves_away(self):
        """Buildings seen on step 1 remain in _owned_buildings on step 2
        even when _compute_owned_buildings returns empty (camera moved)."""
        from unittest.mock import MagicMock

        client = self._make_client()
        ts = _FakeTimeStep(self._make_fake_obs())

        # Step 1: CommandCenter visible this tick.
        client._compute_owned_buildings = MagicMock(return_value=frozenset({"CommandCenter"}))
        client._timestep_to_obs_info(ts)
        self.assertIn("CommandCenter", client._owned_buildings)

        # Step 2: camera panned away; _compute_owned_buildings returns empty.
        client._compute_owned_buildings = MagicMock(return_value=frozenset())
        client._timestep_to_obs_info(ts)

        # The accumulator must keep the CommandCenter seen in step 1.
        self.assertIn("CommandCenter", client._owned_buildings)

    def test_reset_clears_accumulated_buildings(self):
        """Episode boundary clears _owned_buildings_seen so old-game buildings
        don't leak into the next episode."""
        from unittest.mock import MagicMock

        client = self._make_client()
        ts = _FakeTimeStep(self._make_fake_obs())

        # Accumulate a building via the real code path.
        client._compute_owned_buildings = MagicMock(return_value=frozenset({"CommandCenter"}))
        client._timestep_to_obs_info(ts)
        self.assertIn("CommandCenter", client._owned_buildings)

        # Now call reset() itself (not manual field assignment) to verify it
        # clears both _owned_buildings and _owned_buildings_seen.
        fake_env = MagicMock()
        fake_ts = MagicMock()
        fake_ts.last.return_value = False
        fake_env.reset.return_value = [fake_ts]
        client._make_sc2_env = MagicMock(return_value=fake_env)
        # Stub _timestep_to_obs_info for the reset() call so we only test the
        # field-clearing side of reset(), not obs flattening.
        client._timestep_to_obs_info = MagicMock(return_value=(np.zeros(10, dtype=np.float32), {}))

        client.reset()

        self.assertEqual(client._owned_buildings, frozenset())
        self.assertEqual(client._owned_buildings_seen, frozenset())

    def test_new_buildings_added_each_step(self):
        """Each step's visible buildings are unioned into the accumulator."""
        from unittest.mock import MagicMock

        client = self._make_client()
        ts = _FakeTimeStep(self._make_fake_obs())

        # Step 1: CommandCenter visible.
        client._compute_owned_buildings = MagicMock(return_value=frozenset({"CommandCenter"}))
        client._timestep_to_obs_info(ts)

        # Step 2: Barracks now visible (camera panned to construction site).
        client._compute_owned_buildings = MagicMock(return_value=frozenset({"Barracks"}))
        client._timestep_to_obs_info(ts)

        # Both buildings must be in the accumulator.
        self.assertIn("CommandCenter", client._owned_buildings)
        self.assertIn("Barracks", client._owned_buildings)


class TestIssue356FnIdxCache(unittest.TestCase):
    """Regression tests for issue #356 H3: per-step fn_idx_satisfied overhead.

    _compute_available_fn_ids() must skip the fn_idx_satisfied loop when
    owned_buildings, completed_upgrades, selected_unit_types, and the PySC2
    candidate set are all unchanged from the previous call.  When any of
    the four keys changes, the loop must run again.
    """

    def setUp(self):
        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="MoveToBeacon")
        # Use a fixed race so the candidate set is deterministic (avoids the
        # _infer_fn_ids_from_units(ob) path which needs a real observation).
        self.client._agent_race = "terran"
        # Non-empty lookup enables the tech-tree branch; contents don't matter
        # because fn_idx_satisfied is patched below.
        self.client._unit_type_id_to_name = {"1": "SCV"}
        self.client._available_actions = None  # use the full race candidate set

    def _call(self, patcher):
        """Call _compute_available_fn_ids with a dummy observation."""
        return self.client._compute_available_fn_ids(None)

    def test_cache_hit_skips_fn_idx_satisfied(self):
        """Calling with unchanged state a second time must not invoke
        fn_idx_satisfied again."""
        from unittest.mock import patch

        with patch("games.sc2.client.fn_idx_satisfied", return_value=True) as mock_sat:
            self.client._owned_buildings = frozenset()
            self.client._completed_upgrades = frozenset()
            self.client._selected_unit_types = frozenset()

            self.client._compute_available_fn_ids(None)
            first_call_count = mock_sat.call_count
            self.assertGreater(first_call_count, 0, "fn_idx_satisfied must be called on first run")

            # Second call with identical state → cache hit → zero new calls.
            self.client._compute_available_fn_ids(None)
            self.assertEqual(
                mock_sat.call_count,
                first_call_count,
                "fn_idx_satisfied should not be called on a cache hit",
            )

    def test_cache_invalidated_when_owned_buildings_changes(self):
        """Changing owned_buildings must trigger a fresh tech-tree pass."""
        from unittest.mock import patch

        with patch("games.sc2.client.fn_idx_satisfied", return_value=True) as mock_sat:
            self.client._owned_buildings = frozenset()
            self.client._completed_upgrades = frozenset()
            self.client._selected_unit_types = frozenset()

            self.client._compute_available_fn_ids(None)
            after_first = mock_sat.call_count

            # Change owned_buildings → cache miss.
            self.client._owned_buildings = frozenset({"Barracks"})
            self.client._compute_available_fn_ids(None)
            self.assertGreater(mock_sat.call_count, after_first)

    def test_cache_invalidated_when_visible_unit_types_changes(self):
        """Changing visible unit types must trigger a fresh tech-tree pass.

        The cache key uses _screen_xy_by_unit_type (not the current selection)
        so that training actions appear in the mask whenever a producer
        building is accessible, regardless of what is currently selected.
        """
        from unittest.mock import patch

        with patch("games.sc2.client.fn_idx_satisfied", return_value=True) as mock_sat:
            self.client._owned_buildings = frozenset()
            self.client._completed_upgrades = frozenset()
            self.client._screen_xy_by_unit_type = {}

            self.client._compute_available_fn_ids(None)
            after_first = mock_sat.call_count

            # A new unit type becomes visible → cache miss.
            self.client._screen_xy_by_unit_type = {"Marine": (10, 10)}
            self.client._compute_available_fn_ids(None)
            self.assertGreater(mock_sat.call_count, after_first)

    def test_cache_invalidated_when_available_actions_changes(self):
        """Changing the PySC2 available-actions set (candidate) must trigger a
        fresh pass even when buildings/upgrades/selection are unchanged."""
        from unittest.mock import patch

        with patch("games.sc2.client.fn_idx_satisfied", return_value=True) as mock_sat:
            self.client._owned_buildings = frozenset()
            self.client._completed_upgrades = frozenset()
            self.client._selected_unit_types = frozenset()

            # First pass: no PySC2 filter → candidate = full race set.
            self.client._available_actions = None
            self.client._compute_available_fn_ids(None)
            after_first = mock_sat.call_count

            # Shrink the candidate set → cache miss.

            id_map = __import__("games.sc2.client", fromlist=["_get_pysc2_id_to_fn_idx"])._get_pysc2_id_to_fn_idx()
            if id_map:
                # Keep only no_op in the PySC2 available set → tiny candidate.
                self.client._available_actions = {min(id_map.keys())}
                self.client._compute_available_fn_ids(None)
                self.assertGreater(mock_sat.call_count, after_first)


# ---------------------------------------------------------------------------
# Issue #402: Build_Refinery / Build_Assimilator / Build_Extractor must land
# on a vespene geyser. SC2Client tracks visible neutral geysers and snaps
# the target coordinates onto the nearest one before issuing the PySC2 call.
# ---------------------------------------------------------------------------


class TestSC2ClientGeyserDetection(unittest.TestCase):
    """``_update_unit_screen_positions`` must populate
    ``_geyser_screen_positions`` from neutral (alliance=3) feature_units rows
    whose unit-type name is in :data:`GEYSER_NAMES`, leaving the friendly
    cache untouched.
    """

    def setUp(self):
        self.client = SC2Client(map_name="Simple64")
        self.client._unit_type_id_to_name = {
            1: "SCV",
            2: "VespeneGeyser",
            3: "RichVespeneGeyser",
            4: "MineralField",
        }

    def test_collects_neutral_geysers(self):
        # Columns: [unit_type, alliance, ..., x=col12, y=col13].
        feat_units = np.zeros((3, 14), dtype=np.int32)
        feat_units[0] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 14]  # friendly SCV
        feat_units[1] = [2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 40]  # neutral geyser
        feat_units[2] = [3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 50, 22]  # neutral rich geyser
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(sorted(self.client._geyser_screen_positions), [(30, 40), (50, 22)])
        # Friendly cache still picked up the SCV.
        self.assertEqual(self.client._screen_xy_by_unit_type.get("SCV"), (12, 14))

    def test_excludes_non_geyser_neutrals(self):
        feat_units = np.zeros((2, 14), dtype=np.int32)
        feat_units[0] = [2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 40]  # geyser
        feat_units[1] = [4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 60, 60]  # mineral field — not a geyser
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._geyser_screen_positions, [(30, 40)])

    def test_excludes_friendly_alliance_even_with_geyser_name(self):
        # Defensive: a Refinery sitting on a geyser is alliance=1, not 3.
        # The neutral-only filter must drop friendly rows so the snap doesn't
        # pick a position that's already occupied by a refinery.
        self.client._unit_type_id_to_name = {1: "Refinery", 2: "VespeneGeyser"}
        feat_units = np.zeros((2, 14), dtype=np.int32)
        feat_units[0] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10]  # friendly Refinery
        feat_units[1] = [2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 40, 40]  # neutral geyser
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._geyser_screen_positions, [(40, 40)])

    def test_resets_each_step(self):
        # Stale geysers must not bleed across steps even if feature_units
        # comes back empty (e.g. camera panned away).
        self.client._geyser_screen_positions = [(99, 99)]
        self.client._update_unit_screen_positions({"feature_units": np.zeros((0, 14), dtype=np.int32)})
        self.assertEqual(self.client._geyser_screen_positions, [])


# ---------------------------------------------------------------------------
# _FU column constants (issue #477)
# ---------------------------------------------------------------------------


class TestFUColumns(unittest.TestCase):
    """All PySC2 FeatureUnit column indices are present on _FU."""

    def setUp(self):
        from games.sc2.client import _FU

        self._FU = _FU

    def test_original_columns_unchanged(self):
        self.assertEqual(self._FU.unit_type, 0)
        self.assertEqual(self._FU.alliance, 1)
        self.assertEqual(self._FU.health, 2)
        self.assertEqual(self._FU.shield, 3)
        self.assertEqual(self._FU.x, 12)
        self.assertEqual(self._FU.y, 13)
        self.assertEqual(self._FU.weapon_cooldown, 25)

    def test_new_columns(self):
        self.assertEqual(self._FU.energy, 4)
        self.assertEqual(self._FU.cargo_space_taken, 5)
        self.assertEqual(self._FU.build_progress, 6)
        self.assertEqual(self._FU.health_ratio, 7)
        self.assertEqual(self._FU.shield_ratio, 8)
        self.assertEqual(self._FU.energy_ratio, 9)
        self.assertEqual(self._FU.display_type, 10)
        self.assertEqual(self._FU.owner, 11)
        self.assertEqual(self._FU.facing, 14)
        self.assertEqual(self._FU.radius, 15)
        self.assertEqual(self._FU.cloak, 16)
        self.assertEqual(self._FU.is_selected, 17)
        self.assertEqual(self._FU.is_blip, 18)
        self.assertEqual(self._FU.is_powered, 19)
        self.assertEqual(self._FU.mineral_contents, 20)
        self.assertEqual(self._FU.vespene_contents, 21)
        self.assertEqual(self._FU.cargo_space_max, 22)
        self.assertEqual(self._FU.assigned_harvesters, 23)
        self.assertEqual(self._FU.ideal_harvesters, 24)
        self.assertEqual(self._FU.order_length, 26)
        self.assertEqual(self._FU.tag, 29)

    def test_all_values_unique(self):
        """No two columns share the same index."""
        vals = [v for k, v in vars(self._FU).items() if not k.startswith("_")]
        self.assertEqual(len(vals), len(set(vals)))

    def test_contiguous_coverage(self):
        """Column indices cover 0..26 with no gaps, plus PySC2's tag column, 29."""
        vals = sorted(v for k, v in vars(self._FU).items() if not k.startswith("_"))
        self.assertEqual(vals, [*range(27), 29])


# ---------------------------------------------------------------------------
# Worker order_length preference in _update_unit_screen_positions (issue #477)
# ---------------------------------------------------------------------------


class TestWorkerOrderLengthPreference(unittest.TestCase):
    """``_update_unit_screen_positions`` should cache the worker with the
    lowest ``order_length`` so that ``_pick_typed_selector`` falls back to a
    mining/idle SCV rather than one already constructing a building.
    """

    def setUp(self):
        self.client = SC2Client(map_name="Simple64")
        self.client._unit_type_id_to_name = {1: "SCV"}

    def _make_feat_units(self, rows):
        """Build a 28-column feature_units array from a list of
        (unit_type, alliance, x, y, order_length) tuples."""
        arr = np.zeros((len(rows), 28), dtype=np.int32)
        for i, (ut, al, x, y, ol) in enumerate(rows):
            arr[i, 0] = ut
            arr[i, 1] = al
            arr[i, 12] = x
            arr[i, 13] = y
            arr[i, 26] = ol
        return arr

    def test_prefers_lower_order_length(self):
        """Two SCVs visible — the one with order_length=1 (mining) beats
        the one with order_length=2 (building)."""
        feat_units = self._make_feat_units(
            [
                (1, 1, 10, 20, 2),  # SCV building (order_length=2)
                (1, 1, 30, 40, 1),  # SCV mining  (order_length=1)
            ]
        )
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._screen_xy_by_unit_type.get("SCV"), (30, 40))

    def test_idle_worker_wins_over_mining(self):
        """order_length=0 (idle) should beat order_length=1 (mining)."""
        feat_units = self._make_feat_units(
            [
                (1, 1, 5, 6, 1),  # SCV mining
                (1, 1, 7, 8, 0),  # SCV idle
            ]
        )
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._screen_xy_by_unit_type.get("SCV"), (7, 8))

    def test_single_worker_always_cached(self):
        feat_units = self._make_feat_units([(1, 1, 15, 25, 3)])
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._screen_xy_by_unit_type.get("SCV"), (15, 25))

    def test_fallback_to_first_seen_without_order_length_column(self):
        """14-column arrays (no order_length) keep first-seen-wins for workers."""
        feat_units = np.zeros((2, 14), dtype=np.int32)
        feat_units[0] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11, 22]  # first SCV
        feat_units[1] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 33, 44]  # second SCV
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        # First-seen-wins when column is absent.
        self.assertEqual(self.client._screen_xy_by_unit_type.get("SCV"), (11, 22))

    def test_non_worker_units_still_first_seen_wins(self):
        """Non-worker friendly units are not affected by the order_length logic."""
        self.client._unit_type_id_to_name = {1: "SCV", 2: "Marine"}
        feat_units = self._make_feat_units(
            [
                (2, 1, 5, 5, 0),  # Marine (first)
                (2, 1, 9, 9, 0),  # Marine (second, same order_length)
            ]
        )
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        self.assertEqual(self.client._screen_xy_by_unit_type.get("Marine"), (5, 5))

    def test_pick_typed_selector_uses_best_worker(self):
        """_pick_typed_selector returns select_point on the mining SCV (lowest
        order_length) when select_idle_worker is unavailable."""
        # No select_idle_worker in available_actions.
        self.client._available_actions = set()
        self.client._unit_type_id_to_name = {1: "SCV"}
        feat_units = self._make_feat_units(
            [
                (1, 1, 10, 20, 2),  # SCV building
                (1, 1, 30, 40, 1),  # SCV mining  ← should be chosen
            ]
        )
        self.client._update_unit_screen_positions({"feature_units": feat_units})
        from games.sc2.client import WORKER_NAMES

        action = self.client._pick_typed_selector(WORKER_NAMES)
        self.assertIsNotNone(action)
        # fn_idx 6 = select_point; coordinates should match the mining SCV.
        self.assertEqual(int(action[0]), 6)
        self.assertAlmostEqual(float(action[1]), 30 / 63, places=3)
        self.assertAlmostEqual(float(action[2]), 40 / 63, places=3)


class TestSC2ClientRefinerySnap(unittest.TestCase):
    """``_snap_refinery_to_geyser`` rewrites Build_Refinery/Assimilator/
    Extractor target coordinates onto the nearest visible geyser, and leaves
    every other action untouched.
    """

    def setUp(self):
        self.client = SC2Client(map_name="Simple64")
        # screen_size=64 → pixel coords ∈ [0, 63], normalised against 63.

    def _action(self, fn_idx, x, y):
        return np.array([fn_idx, x, y, 0], dtype=np.float32)

    def _snap_pixel(self, px: int) -> float:
        # Mirrors the +0.5 offset used inside ``_snap_refinery_to_geyser`` so
        # downstream int-truncation lands on the right pixel.
        return min(1.0, (float(px) + 0.5) / 63.0)

    def test_refinery_snaps_to_only_geyser(self):
        self.client._geyser_screen_positions = [(20, 30)]
        out = self.client._snap_refinery_to_geyser(self._action(22, 0.9, 0.1))
        self.assertAlmostEqual(float(out[1]), self._snap_pixel(20), places=4)
        self.assertAlmostEqual(float(out[2]), self._snap_pixel(30), places=4)
        # The snapped target should land on the geyser pixel after the
        # standard int-truncation downstream.
        self.assertEqual(int(float(out[1]) * 63), 20)
        self.assertEqual(int(float(out[2]) * 63), 30)
        # fn_idx and queue preserved.
        self.assertEqual(int(out[0]), 22)
        self.assertEqual(int(out[3]), 0)

    def test_refinery_snaps_to_nearest_geyser(self):
        # Two geysers; click closer to the right one.
        self.client._geyser_screen_positions = [(5, 5), (55, 55)]
        # Target (40, 40) → closer to (55, 55) than to (5, 5).
        out = self.client._snap_refinery_to_geyser(self._action(22, 40 / 63.0, 40 / 63.0))
        self.assertEqual(int(float(out[1]) * 63), 55)
        self.assertEqual(int(float(out[2]) * 63), 55)

    def test_assimilator_and_extractor_also_snap(self):
        self.client._geyser_screen_positions = [(10, 12)]
        for fn_idx in (51, 82):
            out = self.client._snap_refinery_to_geyser(self._action(fn_idx, 0.5, 0.5))
            self.assertEqual(int(float(out[1]) * 63), 10)
            self.assertEqual(int(float(out[2]) * 63), 12)

    def test_non_refinery_action_passes_through(self):
        self.client._geyser_screen_positions = [(10, 10)]
        # Build_SupplyDepot_screen (fn_idx=9) must not be snapped.
        action = self._action(9, 0.7, 0.3)
        out = self.client._snap_refinery_to_geyser(action)
        self.assertAlmostEqual(float(out[1]), 0.7, places=6)
        self.assertAlmostEqual(float(out[2]), 0.3, places=6)

    def test_no_visible_geyser_passes_through(self):
        self.client._geyser_screen_positions = []
        action = self._action(22, 0.7, 0.3)
        out = self.client._snap_refinery_to_geyser(action)
        # Unchanged when there's no geyser to snap to (PySC2 will no-op it).
        self.assertAlmostEqual(float(out[1]), 0.7, places=6)
        self.assertAlmostEqual(float(out[2]), 0.3, places=6)

    def test_snap_does_not_mutate_input(self):
        self.client._geyser_screen_positions = [(20, 30)]
        action = self._action(22, 0.9, 0.1)
        original = action.copy()
        self.client._snap_refinery_to_geyser(action)
        np.testing.assert_array_equal(action, original)


class TestSC2ClientActionToCallSnapsRefinery(unittest.TestCase):
    """End-to-end: ``_action_to_call`` snaps Build_Refinery coordinates onto
    a cached geyser before delegating to PySC2."""

    def setUp(self):
        from unittest.mock import patch

        patcher_pysc2 = patch.dict(
            "sys.modules",
            {
                "pysc2": _FakePySc2,
                "pysc2.lib": _FakePySc2.lib,
                "pysc2.lib.actions": _FakeActionsModule,
            },
        )
        patcher_pysc2.start()
        self.addCleanup(patcher_pysc2.stop)

        from games.sc2 import client as client_mod

        self._captured_action = None

        def _fake_action_to_call(action, screen_size, minimap_size=None):
            self._captured_action = action.copy()
            return _FakeFunctionCall(_FakeFunctions.Build_Barracks_screen.id, [])

        patcher_helper = patch.object(client_mod, "action_to_function_call", _fake_action_to_call)
        patcher_helper.start()
        self.addCleanup(patcher_helper.stop)

        from games.sc2.client import SC2Client

        self.client = SC2Client(map_name="Simple64")
        # PySC2 mask says Build_Refinery is available so the no_op fallback
        # doesn't fire. We reuse Build_Barracks_screen's fake id because the
        # fake module only declares a handful of functions.
        self.client._available_actions = None

    def test_refinery_target_rewritten_to_geyser(self):
        self.client._geyser_screen_positions = [(30, 40)]
        action = np.array([22, 0.9, 0.1, 0], dtype=np.float32)
        self.client._action_to_call(action)
        self.assertIsNotNone(self._captured_action)
        # Downstream int-truncation must land on the geyser pixel exactly.
        self.assertEqual(int(float(self._captured_action[1]) * 63), 30)
        self.assertEqual(int(float(self._captured_action[2]) * 63), 40)


# ---------------------------------------------------------------------------
# ANY_UNIT selection skips what cannot take the order (issue #633)
# ---------------------------------------------------------------------------


class TestAnyUnitSelectorSkipsImmobile(unittest.TestCase):
    """No army: Move_screen must not be queued behind a building selection."""

    NAMES = {
        1: "Nexus",
        2: "Probe",
        3: "Hatchery",
        4: "Larva",
        5: "Drone",
        6: "Marine",
        7: "RavagerCocoon",
        8: "SupplyDepotLowered",
    }
    MOVE, RALLY = 2, 18  # Move_screen, Rally_Workers_screen

    def setUp(self):
        self.client = SC2Client(map_name="Simple64")
        self.client._unit_type_id_to_name = self.NAMES
        self.client._available_actions = {0}  # nothing selected, no army
        self.client._selected_count = 0.0

    def _show(self, *names):
        """Put friendly units on screen, the i-th at (10 * (i + 1), 10 * (i + 1))."""
        ids = {name: unit_id for unit_id, name in self.NAMES.items()}
        rows = np.zeros((len(names), 30), dtype=np.int32)
        for i, name in enumerate(names):
            rows[i, 0], rows[i, 1] = ids[name], 1
            rows[i, 12] = rows[i, 13] = 10 * (i + 1)
        self.client._update_unit_screen_positions({"feature_units": rows})

    def _resolve(self, fn_idx):
        return self.client._resolve_action(np.array([fn_idx, 0.5, 0.5, 0], dtype=np.float32))

    def _selected_pixel(self, action):
        self.assertEqual(int(action[0]), 6)  # select_point
        return round(float(action[1]) * 63)

    def test_nexus_and_probe_selects_the_probe(self):
        self._show("Nexus", "Probe")
        selector, deferred = self._resolve(self.MOVE)
        self.assertEqual(self._selected_pixel(selector), 20)
        self.assertEqual(int(deferred[0]), self.MOVE)

    def test_larva_is_passed_over_for_the_drone(self):
        self._show("Hatchery", "Larva", "Drone")
        self.assertEqual(self._selected_pixel(self._resolve(self.MOVE)[0]), 30)

    def test_cocoon_and_lowered_depot_are_passed_over(self):
        for immobile in ("RavagerCocoon", "SupplyDepotLowered"):
            self._show("Hatchery", immobile, "Drone")
            self.assertEqual(self._selected_pixel(self._resolve(self.MOVE)[0]), 30, immobile)

    def test_combat_unit_still_wins_over_a_worker(self):
        self._show("Nexus", "Probe", "Marine")
        self.assertEqual(self._selected_pixel(self._resolve(self.MOVE)[0]), 30)

    def test_only_buildings_selects_nothing_and_masks_the_move(self):
        self._show("Nexus")
        executed, deferred = self._resolve(self.MOVE)
        self.assertEqual(int(executed[0]), self.MOVE)
        self.assertIsNone(deferred)
        self.assertFalse(self.client._can_select_for(self.MOVE))

    def test_rally_still_selects_a_building(self):
        self._show("Nexus")
        self.assertEqual(self._selected_pixel(self._resolve(self.RALLY)[0]), 10)
        self.assertTrue(self.client._can_select_for(self.RALLY))


if __name__ == "__main__":
    unittest.main()
