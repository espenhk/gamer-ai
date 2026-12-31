"""Tests for stepping CarRacing without drawing the observation image (issue #656).

Run real CarRacing-v3 (Box2D + pygame); skipped when gymnasium[box2d] is absent.
The identity tests step an env with the skip and one without it side by side
and require exact equality, so they take a few tens of seconds.
"""

from __future__ import annotations

import logging
import unittest
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("Box2D", reason="gymnasium[box2d] not installed (poetry install --with car_racing)")

from gymnasium.envs.box2d.car_racing import CarRacing

from games.car_racing import render_skip
from games.car_racing.env import CarRacingEnv, make_env
from games.car_racing.reward import CarRacingRewardConfig


def _follow_centreline(env: CarRacingEnv) -> np.ndarray:
    """A slow centreline follower that can complete a lap."""
    car = env._env.unwrapped.car
    position = np.array(car.hull.position)
    nearest = int(np.argmin(((env._track_xy - position) ** 2).sum(axis=1)))
    dx, dy = env._track_xy[(nearest + 6) % len(env._track_xy)] - position
    # The car's forward axis is (-sin angle, cos angle).
    error = np.arctan2(-dx, dy) - car.hull.angle
    error = (error + np.pi) % (2 * np.pi) - np.pi
    speed = float(np.hypot(*car.hull.linearVelocity))
    gas = 0.2 if speed < 30 else 0.0
    brake = 0.1 if speed > 36 else 0.0
    return np.array([np.clip(-2.0 * error, -1.0, 1.0), gas, brake], dtype=np.float32)


def _full_throttle(env: CarRacingEnv) -> np.ndarray:
    return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _gentle_straight(env: CarRacingEnv) -> np.ndarray:
    """Too little throttle to spin, no steering: drives straight out of the playfield."""
    speed = float(np.hypot(*env._env.unwrapped.car.hull.linearVelocity))
    return np.array([0.0, 0.2 if speed < 60 else 0.0, 0.0], dtype=np.float32)


def _weave(env: CarRacingEnv) -> np.ndarray:
    """Alternating hard steering with throttle and brake: skids, spins, grass."""
    phase = (env._step_count // 40) % 4
    return np.array(
        [(-1.0, 0.0, 1.0, 0.3)[phase], (0.6, 0.3, 1.0, 0.0)[phase], (0.0, 0.0, 0.0, 0.8)[phase]],
        dtype=np.float32,
    )


def _state(env: CarRacingEnv) -> tuple:
    """Everything in the simulation that the reward or the vector observation can depend on."""
    world = env._env.unwrapped
    bodies = [world.car.hull, *world.car.wheels]
    return (
        [(tuple(b.position), b.angle, tuple(b.linearVelocity), b.angularVelocity) for b in bodies],
        [(w.omega, w.gas, w.brake, w.joint.angle, len(w.tiles)) for w in world.car.wheels],
        world.reward,
        world.tile_visited_count,
        world.new_lap,
    )


class TestIdenticalWithAndWithoutRendering(unittest.TestCase):
    def _run_episode(self, seed: int, policy, max_steps: int, **reward) -> dict:
        config = CarRacingRewardConfig(**reward)
        skipped = CarRacingEnv(config, max_episode_steps=max_steps)
        drawn = CarRacingEnv(config, max_episode_steps=max_steps, skip_state_render=False)
        self.addCleanup(skipped.close)
        self.addCleanup(drawn.close)

        obs_a, info_a = skipped.reset(seed=seed)
        obs_b, info_b = drawn.reset(seed=seed)
        self.assertEqual(obs_a.tobytes(), obs_b.tobytes())
        self.assertEqual(info_a, info_b)
        # Not vacuous: one env really draws and the other really does not.
        self.assertFalse(skipped._env.unwrapped.state.any())
        self.assertTrue(drawn._env.unwrapped.state.any())
        self.assertEqual(skipped._env.unwrapped.track, drawn._env.unwrapped.track)

        total = 0.0
        for step in range(max_steps):
            action = policy(drawn)
            obs_a, reward_a, term_a, trunc_a, info_a = skipped.step(action)
            obs_b, reward_b, term_b, trunc_b, info_b = drawn.step(action)
            self.assertEqual(obs_a.tobytes(), obs_b.tobytes(), f"observation differs at step {step}")
            self.assertEqual((reward_a, term_a, trunc_a), (reward_b, term_b, trunc_b), f"step {step}")
            self.assertEqual(info_a, info_b, f"info differs at step {step}")
            self.assertEqual(_state(skipped), _state(drawn), f"simulation differs at step {step}")
            total += reward_a
            if term_a or trunc_a:
                break
        world = skipped._env.unwrapped
        return {**info_a, "total": total, "tiles": world.tile_visited_count, "track": len(world.track)}

    def test_lap_completion(self):
        for seed in (1, 2):
            with self.subTest(seed=seed):
                episode = self._run_episode(seed, _follow_centreline, max_steps=3000)
                self.assertEqual(episode["termination_reason"], "finish")
                self.assertTrue(episode["lap_finished"])
                self.assertGreater(episode["tiles"] / episode["track"], 0.95)
                self.assertGreater(episode["total"], 500.0)

    def test_off_track_crash(self):
        for seed in (3, 4):
            with self.subTest(seed=seed):
                episode = self._run_episode(seed, _full_throttle, max_steps=1000)
                self.assertEqual(episode["termination_reason"], "crash")
                self.assertGreater(episode["tiles"], 1)

    def test_playfield_exit(self):
        episode = self._run_episode(5, _gentle_straight, max_steps=1500, crash_threshold_m=0)
        self.assertEqual(episode["termination_reason"], "crash")
        self.assertFalse(episode["lap_finished"])

    def test_timeout_with_skids_and_grass(self):
        for seed in (6, 7):
            with self.subTest(seed=seed):
                episode = self._run_episode(seed, _weave, max_steps=600, crash_threshold_m=0)
                self.assertEqual(episode["termination_reason"], "timeout")


class TestLibraryGuard(unittest.TestCase):
    def test_installed_gymnasium_is_a_checked_version(self):
        """Fails when Gymnasium changes the code the skip relies on.

        Training still works then (it renders, with a warning), only slowly.
        games/car_racing/render_skip.py says how to check a new release.
        """
        self.assertIn(render_skip.render_source_fingerprint(CarRacing), render_skip.CHECKED_FINGERPRINTS)

    def test_fingerprint_changes_when_step_changes(self):
        class Changed(CarRacing):
            def step(self, action):
                state, reward, terminated, truncated, info = super().step(action)
                return state, reward + float(state.mean()), terminated, truncated, info

        self.assertNotIn(render_skip.render_source_fingerprint(Changed), render_skip.CHECKED_FINGERPRINTS)

    def test_fingerprint_changes_when_reset_changes(self):
        class Changed(CarRacing):
            def reset(self, *, seed=None, options=None):
                observation, info = super().reset(seed=seed, options=options)
                return observation, {**info, "brightness": float(self.state.mean())}

        self.assertNotIn(render_skip.render_source_fingerprint(Changed), render_skip.CHECKED_FINGERPRINTS)

    def test_fingerprint_changes_when_a_line_is_reindented(self):
        real_getsource = render_skip.inspect.getsource
        line = "        self.state = self._render("

        def reindented(function):
            source = real_getsource(function)
            return source.replace(line, "    " + line) if function is CarRacing.step else source

        self.assertIn(line, real_getsource(CarRacing.step))
        with patch.object(render_skip.inspect, "getsource", reindented):
            self.assertNotIn(render_skip.render_source_fingerprint(CarRacing), render_skip.CHECKED_FINGERPRINTS)

    def test_fingerprint_ignores_trailing_whitespace(self):
        real_getsource = render_skip.inspect.getsource
        expected = render_skip.render_source_fingerprint(CarRacing)

        def padded(function):
            return real_getsource(function).replace("\n", "  \n")

        with patch.object(render_skip.inspect, "getsource", padded):
            self.assertEqual(render_skip.render_source_fingerprint(CarRacing), expected)

    def test_fingerprint_is_none_without_the_expected_methods(self):
        self.assertIsNone(render_skip.render_source_fingerprint(object))

    def test_unknown_source_renders_normally_and_warns(self):
        with patch.object(render_skip, "CHECKED_FINGERPRINTS", {}):
            with self.assertLogs(render_skip.logger, level=logging.WARNING) as logs:
                env = CarRacingEnv(max_episode_steps=10)
        self.addCleanup(env.close)
        self.assertIn("rendering as usual", logs.output[0])
        env.reset(seed=0)
        self.assertNotIn("_render", vars(env._env.unwrapped))
        self.assertTrue(env._env.unwrapped.state.any())


class TestPixelsStillAvailable(unittest.TestCase):
    def _env(self, **kwargs) -> CarRacingEnv:
        env = CarRacingEnv(max_episode_steps=20, **kwargs)
        self.addCleanup(env.close)
        env.reset(seed=0)
        env.step(np.array([0.2, 0.5, 0.0], dtype=np.float32))
        return env

    def test_rgb_array_draw_is_unchanged(self):
        skipped = self._env()._env.unwrapped
        drawn = self._env(skip_state_render=False)._env.unwrapped
        np.testing.assert_array_equal(skipped._render("rgb_array"), drawn._render("rgb_array"))

    def test_render_mode_set_on_the_env_draws_the_observation(self):
        for mode in ("state_pixels", "rgb_array"):
            with self.subTest(mode=mode):
                env = self._env()
                self.assertFalse(env.renders_observation_image)
                env._env.unwrapped.render_mode = mode
                self.assertTrue(env.renders_observation_image)
                env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))
                self.assertTrue(env._env.unwrapped.state.any())

    def test_pixel_observation_game_is_not_skipped(self):
        from framework import cnn_policy

        with patch.object(cnn_policy, "_PIXEL_OBS_GAMES", {"car_racing"}):
            env = self._env(skip_state_render=True)
        self.assertTrue(env.renders_observation_image)
        self.assertTrue(env._env.unwrapped.state.any())

    def test_property_says_whether_the_image_is_drawn(self):
        self.assertFalse(self._env().renders_observation_image)
        self.assertTrue(self._env(skip_state_render=False).renders_observation_image)
        with patch.object(render_skip, "CHECKED_FINGERPRINTS", {}), self.assertLogs(render_skip.logger):
            self.assertTrue(self._env().renders_observation_image)

    def test_skip_can_be_switched_off(self):
        self.assertTrue(self._env(skip_state_render=False)._env.unwrapped.state.any())

    def test_make_env_skips_by_default_and_passes_the_switch_on(self):
        for kwargs, drawn in (({}, False), ({"skip_state_render": False}, True)):
            with self.subTest(**kwargs):
                env = make_env("/nonexistent", max_episode_time_s=1.0, **kwargs)
                self.addCleanup(env.close)
                env.reset(seed=0)
                self.assertEqual(bool(env._env.unwrapped.state.any()), drawn)

    def test_adapter_reads_the_training_param(self):
        from games.car_racing.adapter import CarRacingAdapter

        for params, drawn in (({}, False), ({"skip_state_render": False}, True)):
            with self.subTest(params=params):
                spec = CarRacingAdapter().build_game_spec(
                    "x", "/nonexistent", "w.yaml", "r.yaml", {"in_game_episode_s": 1.0, **params}, None
                )
                env = spec.make_env_fn()
                self.addCleanup(env.close)
                env.reset(seed=0)
                self.assertEqual(bool(env._env.unwrapped.state.any()), drawn)


if __name__ == "__main__":
    unittest.main()
