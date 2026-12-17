"""Tests for the ViZDoom env wrapper.

The ``vizdoom`` package is replaced by a fake module injected into
``sys.modules`` — no engine, no WAD files — so these run anywhere.  The real
engine is exercised by ``tests/integration/test_vizdoom.py``.
"""

from __future__ import annotations

import enum
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

SRC_H, SRC_W = 120, 160


class _Button(enum.Enum):
    MOVE_LEFT = 11
    MOVE_RIGHT = 10
    ATTACK = 0


class _Var(enum.Enum):
    AMMO2 = 19
    HEALTH = 1


class _State:
    def __init__(self, value: int):
        buf = np.zeros((SRC_H, SRC_W), dtype=np.uint8)
        buf[:] = value % 256
        self.screen_buffer = buf


class FakeDoomGame:
    """Scripted DoomGame stand-in: episode ends after ``finish_after`` actions."""

    finish_after = 5
    dead_at_finish = False
    episode_timeout = 0  # 0 = scenario has no timeout

    def __init__(self):
        self.config = None
        self.tics = 0
        self.actions: list[tuple[list[int], int]] = []
        self.closed = False
        self.seed = None
        self.initialised = False
        self._n = 0
        self._dead = False

    # --- configuration ---
    def load_config(self, path):
        self.config = path

    def set_window_visible(self, v):
        self.window_visible = v

    def set_screen_format(self, f):
        self.screen_format = f

    def set_screen_resolution(self, r):
        self.resolution = r

    def set_console_enabled(self, v):
        pass

    def set_doom_config_path(self, p):
        self.doom_config_path = p

    def set_seed(self, s):
        self.seed = s

    def init(self):
        self.initialised = True

    def close(self):
        self.closed = True

    def get_available_buttons(self):
        return [_Button.MOVE_LEFT, _Button.MOVE_RIGHT, _Button.ATTACK]

    def get_available_game_variables(self):
        return [_Var.AMMO2]

    def get_game_variable(self, var):
        return float(50 - self._n)

    # --- episode ---
    def new_episode(self):
        self._n = 0
        self.tics = 0
        self._dead = False

    def make_action(self, buttons, tics=1):
        self.actions.append((list(buttons), tics))
        self._n += 1
        self.tics += tics
        if self._n >= type(self).finish_after:
            self._dead = type(self).dead_at_finish
        return -1.0 if self._n < type(self).finish_after else 101.0

    def is_episode_finished(self):
        return self._n >= type(self).finish_after

    def is_player_dead(self):
        return self._dead

    def get_episode_timeout(self):
        return type(self).episode_timeout

    def get_episode_time(self):
        return self.tics

    def get_state(self):
        if self.is_episode_finished():
            return None
        return _State(self._n * 10)


def _fake_vizdoom_module() -> types.ModuleType:
    mod = types.ModuleType("vizdoom")
    mod.DoomGame = FakeDoomGame
    mod.ScreenFormat = types.SimpleNamespace(GRAY8="GRAY8")
    mod.ScreenResolution = types.SimpleNamespace(RES_160X120="RES_160X120")
    mod.scenarios_path = "/nonexistent"
    return mod


class _EnvTestBase(unittest.TestCase):
    def setUp(self):
        FakeDoomGame.finish_after = 5
        FakeDoomGame.dead_at_finish = False
        FakeDoomGame.episode_timeout = 0
        patcher = patch.dict(sys.modules, {"vizdoom": _fake_vizdoom_module()})
        patcher.start()
        self.addCleanup(patcher.stop)
        import tempfile  # noqa: PLC0415

        tmp = tempfile.NamedTemporaryFile(suffix=".cfg", delete=False)
        tmp.close()
        self.cfg = tmp.name
        import os  # noqa: PLC0415

        self.addCleanup(os.unlink, tmp.name)

    def _env(self, **kw):
        from games.vizdoom.env import VizDoomEnv  # noqa: PLC0415

        kw.setdefault("max_episode_steps", 50)
        return VizDoomEnv(scenario=self.cfg, **kw)

    @staticmethod
    def _act(i: int) -> np.ndarray:
        return np.array([float(i)], dtype=np.float32)


class TestObservation(_EnvTestBase):
    def test_reset_obs_shapes_and_dtypes(self):
        env = self._env(frame_width=32, frame_height=24, frame_stack=3)
        obs, info = env.reset(seed=1)
        self.assertEqual(obs["spatial"].shape, (3, 24, 32))
        self.assertEqual(obs["spatial"].dtype, np.float32)
        self.assertEqual(obs["flat"].shape, (env.obs_spec.dim,))
        self.assertEqual(obs["flat"].dtype, np.float32)
        self.assertTrue(env.observation_space["spatial"].contains(obs["spatial"]))
        self.assertTrue(env.observation_space["flat"].contains(obs["flat"]))
        self.assertEqual(env.n_channels, 3)

    def test_frames_scaled_to_unit_range_and_stack_prefilled(self):
        env = self._env(frame_stack=4)
        obs, _ = env.reset()
        self.assertLessEqual(float(obs["spatial"].max()), 1.0)
        # all stacked frames identical right after reset
        np.testing.assert_array_equal(obs["spatial"][0], obs["spatial"][3])

    def test_stack_is_oldest_first(self):
        env = self._env(frame_stack=2)
        env.reset()
        obs, *_ = env.step(self._act(0))
        # frame value is n*10 at the *new* state; previous frame (reset: 0) comes first
        self.assertAlmostEqual(float(obs["spatial"][0].mean()), 0.0)
        self.assertAlmostEqual(float(obs["spatial"][1].mean()), 10 / 255.0, places=5)

    def test_flat_has_time_frac_and_game_variable(self):
        env = self._env(max_episode_steps=10)
        obs, _ = env.reset()
        self.assertEqual(float(obs["flat"][0]), 0.0)
        self.assertEqual(float(obs["flat"][1]), 50.0)
        obs, *_ = env.step(self._act(0))
        self.assertAlmostEqual(float(obs["flat"][0]), 0.1)

    def test_terminal_obs_uses_blank_frame_without_error(self):
        FakeDoomGame.finish_after = 1
        env = self._env(frame_stack=2)
        env.reset()
        obs, _, terminated, _, _ = env.step(self._act(0))
        self.assertTrue(terminated)
        self.assertEqual(float(obs["spatial"][-1].max()), 0.0)


class TestMemoryBound(_EnvTestBase):
    def test_frame_buffer_never_exceeds_stack(self):
        FakeDoomGame.finish_after = 10_000
        env = self._env(frame_stack=4, max_episode_steps=300)
        env.reset()
        for _ in range(250):
            env.step(self._act(0))
            self.assertLessEqual(len(env._frames), 4)

    def test_reset_clears_episode_bookkeeping(self):
        env = self._env()
        env.reset()
        env.step(self._act(1))
        env.step(self._act(2))
        self.assertTrue(env._episode_action_counts)
        env.reset()
        self.assertEqual(env._episode_action_counts, {})
        self.assertEqual(len(env._frames), env._frame_stack)


class TestActions(_EnvTestBase):
    def test_index_maps_to_button_vector_and_frame_skip(self):
        env = self._env(frame_skip=3)
        env.reset()
        env.step(self._act(5))  # 5 = 0b101 → MOVE_LEFT + ATTACK
        buttons, tics = env._game.actions[-1]
        self.assertEqual(buttons, [1, 0, 1])
        self.assertEqual(tics, 3)

    def test_action_space_matches_table(self):
        env = self._env()
        self.assertEqual(env.n_actions, 8)
        self.assertEqual(float(env.action_space.high[0]), 7.0)

    def test_single_mode_table(self):
        env = self._env(action_mode="single")
        self.assertEqual(env.n_actions, 4)

    def test_out_of_range_index_is_noop(self):
        env = self._env()
        env.reset()
        env.step(self._act(99))
        self.assertEqual(env._game.actions[-1][0], [0, 0, 0])

    def test_action_counts_and_names_on_terminal(self):
        FakeDoomGame.finish_after = 3
        env = self._env()
        env.reset()
        env.step(self._act(1))
        env.step(self._act(1))
        _, _, terminated, truncated, info = env.step(self._act(4))
        self.assertTrue(terminated or truncated)
        self.assertEqual(info["episode_action_counts"], {1: 2, 4: 1})
        self.assertEqual(info["episode_action_name_map"][0], "noop")
        self.assertEqual(info["episode_action_name_map"][1], "move_left")
        self.assertEqual(info["episode_action_name_map"][4], "attack")
        self.assertEqual(info["episode_action_name_map"][3], "move_left+move_right")


class TestTermination(_EnvTestBase):
    def test_scenario_finish_is_terminated_with_native_reward(self):
        FakeDoomGame.finish_after = 2
        env = self._env()
        env.reset()
        _, r1, t1, tr1, i1 = env.step(self._act(0))
        self.assertFalse(t1 or tr1)
        self.assertEqual(r1, -1.0)
        _, r2, t2, tr2, i2 = env.step(self._act(0))
        self.assertTrue(t2)
        self.assertFalse(tr2)
        self.assertEqual(i2["native_reward"], 101.0)
        self.assertEqual(i2["termination_reason"], "finish")
        self.assertFalse(i2["timed_out"])

    def test_step_cap_truncates(self):
        FakeDoomGame.finish_after = 10_000
        env = self._env(max_episode_steps=3)
        env.reset()
        flags = [env.step(self._act(0))[2:4] for _ in range(3)]
        self.assertEqual(flags[0], (False, False))
        self.assertEqual(flags[2], (False, True))

    def test_scenario_timeout_is_truncation_not_termination(self):
        FakeDoomGame.finish_after = 2
        FakeDoomGame.episode_timeout = 8  # 2 steps x 4 tics
        env = self._env(frame_skip=4)
        env.reset()
        env.step(self._act(0))
        _, _, terminated, truncated, info = env.step(self._act(0))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["termination_reason"], "timeout")

    def test_death_reason_and_penalty(self):
        FakeDoomGame.finish_after = 1
        FakeDoomGame.dead_at_finish = True
        from games.vizdoom.reward import VizDoomRewardConfig  # noqa: PLC0415

        env = self._env(reward_config=VizDoomRewardConfig(death_penalty=-50.0, terminal_bonus=7.0))
        env.reset()
        _, reward, terminated, _, info = env.step(self._act(0))
        self.assertTrue(terminated)
        self.assertEqual(info["termination_reason"], "death")
        self.assertEqual(reward, 101.0 - 50.0)

    def test_terminal_bonus_applied_on_success(self):
        FakeDoomGame.finish_after = 1
        from games.vizdoom.reward import VizDoomRewardConfig  # noqa: PLC0415

        env = self._env(reward_config=VizDoomRewardConfig(terminal_bonus=7.0, step_penalty=-1.0))
        env.reset()
        _, reward, *_ = env.step(self._act(0))
        self.assertEqual(reward, 101.0 - 1.0 + 7.0)


class TestEpisodeTimeLimit(_EnvTestBase):
    def test_roundtrip(self):
        env = self._env(frame_skip=5, max_episode_steps=70)
        self.assertAlmostEqual(env.get_episode_time_limit(), 70 * 5 / 35.0)
        env.set_episode_time_limit(7.0)
        self.assertEqual(env._max_episode_steps, 49)

    def test_set_limit_never_zero(self):
        env = self._env()
        env.set_episode_time_limit(0.0)
        self.assertEqual(env._max_episode_steps, 1)


class TestSetupAndFactory(_EnvTestBase):
    def test_game_is_configured_headless_gray8(self):
        env = self._env()
        g = env._game
        self.assertTrue(g.initialised)
        self.assertFalse(g.window_visible)
        self.assertEqual(g.screen_format, "GRAY8")
        self.assertEqual(g.resolution, "RES_160X120")

    def test_engine_ini_redirected_out_of_cwd_and_cleaned_up(self):
        import os  # noqa: PLC0415

        env = self._env()
        ini = env._game.doom_config_path
        self.assertNotEqual(os.path.dirname(ini), os.getcwd())
        self.assertTrue(os.path.isdir(os.path.dirname(ini)))
        env.close()
        self.assertFalse(os.path.exists(os.path.dirname(ini)))

    def test_seed_forwarded_on_reset(self):
        env = self._env()
        env.reset(seed=42)
        self.assertEqual(env._game.seed, 42)

    def test_close_closes_game(self):
        env = self._env()
        env.close()
        self.assertTrue(env._game.closed)

    def test_invalid_sizes_rejected(self):
        with self.assertRaises(ValueError):
            self._env(frame_width=500)
        with self.assertRaises(ValueError):
            self._env(frame_stack=0)

    def test_scenario_info_reports_buttons_and_variables(self):
        from games.vizdoom.env import scenario_info  # noqa: PLC0415

        buttons, variables = scenario_info(self.cfg)
        self.assertEqual(buttons, ["move_left", "move_right", "attack"])
        self.assertEqual(variables, ["ammo2"])

    def test_make_env_reads_reward_config(self):
        import os  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        from games.vizdoom.env import make_env  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "reward_config.yaml"), "w") as f:
                f.write("terminal_bonus: 9.0\n")
            env = make_env(d, scenario=self.cfg, max_episode_time_s=10.0, frame_skip=5)
            self.assertEqual(env._reward_config.terminal_bonus, 9.0)
            self.assertEqual(env._max_episode_steps, 70)

    def test_unknown_scenario_name_raises(self):
        from games.vizdoom.env import resolve_scenario_path  # noqa: PLC0415

        with self.assertRaises(FileNotFoundError):
            resolve_scenario_path("definitely_not_a_scenario")


if __name__ == "__main__":
    unittest.main()
