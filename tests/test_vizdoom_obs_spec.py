"""Tests for the ViZDoom observation spec and action table."""

from __future__ import annotations

import unittest

import numpy as np

from games.vizdoom.actions import (
    MAX_COMBINATION_BUTTONS,
    build_button_table,
    build_discrete_actions,
    button_name,
)
from games.vizdoom.obs_spec import (
    BASE_OBS_DIM,
    GAME_VARIABLE_SCALE,
    OBS_NAMES,
    OBS_SCALES,
    VIZDOOM_OBS_SPEC,
    build_obs_spec,
)


class TestObsSpec(unittest.TestCase):
    def test_default_spec_is_time_plus_ammo(self):
        self.assertEqual(OBS_NAMES, ["time_frac", "ammo2"])
        self.assertEqual(BASE_OBS_DIM, 2)
        self.assertEqual(VIZDOOM_OBS_SPEC.dim, 2)

    def test_scales(self):
        np.testing.assert_array_equal(OBS_SCALES, np.array([1.0, GAME_VARIABLE_SCALE], dtype=np.float32))

    def test_build_spec_one_dim_per_variable(self):
        spec = build_obs_spec(["health", "armor", "ammo2"])
        self.assertEqual(spec.names, ["time_frac", "health", "armor", "ammo2"])
        self.assertEqual(spec.scales.dtype, np.float32)

    def test_build_spec_no_variables(self):
        self.assertEqual(build_obs_spec([]).names, ["time_frac"])


class TestActionTable(unittest.TestCase):
    def test_combinations_enumerates_all_subsets(self):
        table = build_button_table(3, "combinations")
        self.assertEqual(table.shape, (8, 3))
        self.assertTrue((table[0] == 0).all())  # no-op first
        self.assertEqual(len({tuple(r) for r in table}), 8)

    def test_single_is_noop_plus_one_hot(self):
        table = build_button_table(3, "single")
        self.assertEqual(table.shape, (4, 3))
        np.testing.assert_array_equal(table[1:], np.eye(3, dtype=np.int8))

    def test_discrete_actions_are_index_rows(self):
        acts = build_discrete_actions(3, "combinations")
        self.assertEqual(acts.shape, (8, 1))
        self.assertEqual(acts.dtype, np.float32)
        np.testing.assert_array_equal(acts[:, 0], np.arange(8))

    def test_too_many_buttons_for_combinations(self):
        with self.assertRaises(ValueError):
            build_button_table(MAX_COMBINATION_BUTTONS + 1, "combinations")
        # single mode still fine
        self.assertEqual(
            build_button_table(MAX_COMBINATION_BUTTONS + 1, "single").shape[0], MAX_COMBINATION_BUTTONS + 2
        )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_button_table(0)
        with self.assertRaises(ValueError):
            build_button_table(3, "bogus")

    def test_button_name(self):
        class _B:
            name = "MOVE_LEFT"

        self.assertEqual(button_name(_B(), 0), "move_left")
        self.assertEqual(button_name(object(), 4), "button_4")


if __name__ == "__main__":
    unittest.main()
