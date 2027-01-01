"""CarRacing standard score and held-out evaluation (issue #655).

The real-env tests need ``gymnasium[box2d]`` and are skipped without it; the
SB3 one also needs ``stable-baselines3``.  CI runs the file with Box2D in the
``car-racing`` job and, for the SB3 case, in ``test-sb3``.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from framework.analytics import GreedySimResult
from framework.evaluate import (
    HELD_OUT_SEED_BASE,
    check_training_seed,
    held_out_seeds,
    summarise,
)
from framework.training import _episode_metrics_suffix, _game_extras_from_info


def _car_env_class():
    try:
        # Check the modules themselves: without them gymnasium raises
        # DependencyNotInstalled, which is not an ImportError.
        import Box2D  # noqa: F401
        import pygame  # noqa: F401
    except ImportError as exc:
        raise unittest.SkipTest(f"gymnasium[box2d] not installed: {exc}") from exc
    from games.car_racing.env import CarRacingEnv

    return CarRacingEnv


class TestHeldOutSeeds(unittest.TestCase):
    def test_fixed_list_and_longer_list_extends_shorter(self):
        self.assertEqual(held_out_seeds(3), [HELD_OUT_SEED_BASE + i for i in range(3)])
        self.assertEqual(held_out_seeds(100)[:3], held_out_seeds(3))
        with self.assertRaises(ValueError):
            held_out_seeds(0)

    def test_training_seed_in_reserved_range_is_rejected(self):
        with self.assertRaises(ValueError):
            check_training_seed("car_racing", {"seed": HELD_OUT_SEED_BASE + 5})
        check_training_seed("car_racing", {"seed": 0})
        check_training_seed("car_racing", {})
        check_training_seed("tmnf", {"seed": HELD_OUT_SEED_BASE})


class TestExtrasAndSummary(unittest.TestCase):
    def test_episode_metrics_reach_game_extras_and_log_line(self):
        info = {
            "episode_native_return": 850.0,
            "episode_metrics": {"standard_score": 850.0, "lap_completed": False},
        }
        extras = _game_extras_from_info(info, improved=False)
        self.assertEqual(extras["native_return"], 850.0)
        self.assertEqual(extras["standard_score"], 850.0)
        self.assertIs(extras["lap_completed"], False)
        self.assertIn("standard_score=850.0", _episode_metrics_suffix(info))
        self.assertEqual(_episode_metrics_suffix({}), "")

    def test_old_greedy_record_still_loads(self):
        old = {"sim": 1, "reward": 5.0, "improved": True, "throttle_counts": [0, 0, 0], "total_steps": 3}
        sim = GreedySimResult.from_dict(old)
        self.assertIsNone(sim.extra("standard_score"))

    def test_summarise(self):
        rows = [
            {"reward": 1.0, "native_return": 950.0, "standard_score": 950.0, "lap_completed": True, "lap_time_s": 10.0},
            {"reward": 3.0, "native_return": 100.0, "standard_score": 50.0, "lap_completed": False},
        ]
        summary = summarise(rows, solved_score=900.0)
        self.assertEqual(summary["standard_score"], {"mean": 500.0, "std": 450.0, "median": 500.0})
        self.assertEqual(summary["share_at_solved_score"], 0.5)
        self.assertEqual(summary["lap_completion_rate"], 0.5)
        self.assertEqual(summary["lap_time_s"], {"mean": 10.0, "median": 10.0, "best": 10.0})
        self.assertEqual(summary["estimated_episodes"], 0)
        self.assertNotIn("note", summary)

    def test_non_standard_episode_length_is_noted(self):
        from games.car_racing.reward import episode_length_note

        self.assertIsNone(episode_length_note({"in_game_episode_s": 20.0}))
        self.assertIn("not comparable", episode_length_note({"in_game_episode_s": 10}))

    def test_training_refuses_a_held_out_seed(self):
        from framework.obs_spec import ObsDim, ObsSpec
        from framework.run_config import GameSpec, RunConfig
        from framework.training import train_rl

        def _no_env():
            raise AssertionError("the seed must be rejected before an env is built")

        with tempfile.TemporaryDirectory() as tmp:
            game = GameSpec(
                experiment_name="seed",
                track="seed",
                make_env_fn=_no_env,
                obs_spec=ObsSpec([ObsDim("f", 1.0, "f")]),
                head_names=["a"],
                discrete_actions=np.zeros((1, 1), dtype=np.float32),
                weights_file=f"{tmp}/policy_weights.yaml",
                reward_config_file=f"{tmp}/reward_config.yaml",
                game_name="gym_classic",
            )
            config = RunConfig(
                n_sims=1, in_game_episode_s=1.0, policy_type="sac", policy_params={"seed": HELD_OUT_SEED_BASE}
            )
            with self.assertRaisesRegex(ValueError, "reserved for held-out"):
                train_rl(game, config, no_interrupt=True)


class TestEnvStandardScore(unittest.TestCase):
    """Real CarRacing env."""

    def setUp(self):
        _car_env_class()

    @staticmethod
    def _actions(n):
        rng = np.random.default_rng(0)
        return [np.array([rng.uniform(-0.3, 0.3), 0.6, 0.0], dtype=np.float32) for _ in range(n)]

    def _play(self, seed, actions, **config):
        from games.car_racing.reward import CarRacingRewardConfig

        cfg = CarRacingRewardConfig(**config)
        env = _car_env_class()(cfg, max_episode_steps=len(actions))
        try:
            env.reset(seed=seed)
            shaped, steps, info = 0.0, 0, {}
            for action in actions:
                _, reward, terminated, truncated, info = env.step(action)
                shaped += reward
                steps += 1
                if terminated or truncated:
                    break
        finally:
            env.close()
        return shaped, steps, info, cfg

    def test_native_return_is_the_sum_of_gymnasium_rewards(self):
        import gymnasium as gym

        actions = self._actions(120)
        raw = gym.make("CarRacing-v3", continuous=True, max_episode_steps=len(actions))
        try:
            raw.reset(seed=3)
            expected = sum(float(raw.step(a)[1]) for a in actions)
        finally:
            raw.close()
        shaped, steps, info, cfg = self._play(3, actions, crash_threshold_m=0.0)
        self.assertEqual(steps, len(actions))
        self.assertAlmostEqual(info["episode_native_return"], expected)
        self.assertAlmostEqual(info["episode_metrics"]["standard_score"], expected)
        self.assertFalse(info["episode_metrics"]["lap_completed"])
        self.assertGreater(info["episode_metrics"]["tiles_visited"], 1)
        self.assertAlmostEqual(shaped, expected + cfg.step_penalty * steps)

    def test_off_track_termination_charges_the_steps_not_run(self):
        actions = self._actions(100)
        shaped, steps, info, cfg = self._play(3, actions, crash_threshold_m=1e-9, off_track_patience_steps=5)
        self.assertEqual(info["termination_reason"], "crash")
        remaining = len(actions) - steps
        native = info["episode_native_return"]
        self.assertAlmostEqual(info["episode_metrics"]["standard_score"], native - 0.1 * remaining)
        self.assertAlmostEqual(shaped, native + cfg.step_penalty * steps + remaining * (-0.1 + cfg.step_penalty))

    def test_second_episode_on_one_env_starts_from_zero(self):
        env = _car_env_class()(max_episode_steps=30)
        try:
            for seed in (3, 4):
                env.reset(seed=seed)
                total = 0.0
                for action in self._actions(30):
                    info = env.step(action)[4]
                    total += info["native_reward"]
                self.assertAlmostEqual(info["episode_native_return"], total)
        finally:
            env.close()

    def test_episode_after_an_off_track_cut_off_matches_a_fresh_env(self):
        """``reset()`` forgets the cut-off: same rewards and same cut-off as on a new env."""
        action = np.array([0.0, 0.3, 0.0], dtype=np.float32)

        def _episode(env):
            env.reset(seed=0)
            steps, info = [], {}
            for _ in range(1000):
                _, reward, terminated, truncated, info = env.step(action)
                steps.append((reward, terminated, truncated))
                if terminated or truncated:
                    break
            return steps, info["termination_reason"], info["episode_metrics"]

        used, fresh = (_car_env_class()(max_episode_steps=1000) for _ in range(2))
        try:
            first_steps, reason, metrics = _episode(used)
            self.assertEqual(reason, "crash")
            self.assertTrue(metrics["off_track_cutoff"])
            self.assertLess(len(first_steps), 1000)
            self.assertTrue(any(reward > 0 for reward, _, _ in first_steps))
            second = _episode(used)
            self.assertEqual(second, _episode(fresh))
        finally:
            used.close()
            fresh.close()

    def test_eval_score_is_plain_gymnasiums_even_off_the_track(self):
        """Gas 0.3 without steering leaves the track (and later the playfield)."""
        import gymnasium as gym

        from framework.evaluate import evaluate_policy
        from games.car_racing.adapter import CarRacingAdapter

        action = np.array([0.0, 0.3, 0.0], dtype=np.float32)

        class _Constant:
            LOOP_TYPE = "constant"

            def on_episode_start(self, **kwargs):
                pass

            def __call__(self, obs):
                return action

        raw = gym.make("CarRacing-v3", continuous=True, max_episode_steps=1000)
        try:
            raw.reset(seed=0)
            plain, done = 0.0, False
            while not done:
                _, reward, terminated, truncated, _ = raw.step(action)
                plain += float(reward)
                done = terminated or truncated
        finally:
            raw.close()

        with tempfile.TemporaryDirectory() as tmp:
            spec = CarRacingAdapter().build_game_spec(
                "x", tmp, f"{tmp}/w.yaml", f"{tmp}/reward_config.yaml", {"in_game_episode_s": 20.0}, None
            )
            row = evaluate_policy(spec, _Constant(), [0])[0]
            env = spec.make_env_fn()  # the training env: cuts off off-track
            # The same env evaluation uses, which by default does not draw the image.
            self.assertFalse(env.renders_observation_image)
            try:
                env.reset(seed=0)
                training_reward, done = 0.0, False
                while not done:
                    _, reward, terminated, truncated, info = env.step(action)
                    training_reward += reward
                    done = terminated or truncated
            finally:
                env.close()

        self.assertAlmostEqual(row["standard_score"], plain)
        self.assertTrue(row["off_track_cutoff"])
        self.assertFalse(row["standard_score_estimated"])
        self.assertAlmostEqual(row["reward"], training_reward)
        # The training record of the same actions is only an estimate, and here too high.
        self.assertTrue(info["episode_metrics"]["standard_score_estimated"])
        self.assertGreater(info["episode_metrics"]["standard_score"], plain + 10)

    def test_finishing_needs_every_tile_and_reports_lap_time(self):
        env = _car_env_class()(max_episode_steps=20)
        try:
            env.reset(seed=0)
            inner = env._env.unwrapped
            # Tile 0 is already visited at reset, so Gymnasium's
            # lap_complete_percent branch (only on a first visit of tile 0) is dead.
            self.assertTrue(inner.road[0].road_visited)
            action = np.zeros(3, dtype=np.float32)
            inner.tile_visited_count = len(inner.track) - 1
            self.assertFalse(env.step(action)[2])
            inner.tile_visited_count = len(inner.track)
            _, reward, terminated, _, info = env.step(action)
        finally:
            env.close()
        self.assertTrue(terminated)
        self.assertTrue(info["episode_metrics"]["lap_completed"])
        self.assertAlmostEqual(info["finish_time_s"], 2 / 50)
        self.assertAlmostEqual(reward, info["native_reward"] - 0.1 + 100.0)


class TestEvalCommand(unittest.TestCase):
    """``main.py <experiment> --game car_racing --eval`` on tiny saved policies."""

    def setUp(self):
        _car_env_class()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name, "exp")
        self.dir.mkdir()

    def _write_params(self, **params):
        base = {"n_sims": 1, "in_game_episode_s": 1.0, **params}
        Path(self.dir, "training_params.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
        Path(self.dir, "reward_config.yaml").write_text("native_reward_scale: 1.0\n", encoding="utf-8")

    def _eval(self, output, *extra):
        from framework.evaluate import eval_saved_policy
        from framework.game_adapter import GAME_ADAPTERS
        from main import _build_arg_parser

        path = os.path.join(self.dir, output)
        args = _build_arg_parser().parse_args(
            [str(self.dir), "--game", "car_racing", "--eval", "--num-episodes", "2", "--eval-output", path, *extra]
        )
        eval_saved_policy(GAME_ADAPTERS["car_racing"](), args)
        return Path(path).read_text(encoding="utf-8")

    def test_champion_eval_is_reproducible(self):
        from framework.policies import WeightedLinearPolicy
        from games.car_racing.obs_spec import CAR_RACING_OBS_SPEC

        self._write_params(policy_type="genetic", policy_params={"population_size": 2, "elite_k": 1})
        # Creates a random champion file, as a finished run would leave behind.
        WeightedLinearPolicy(CAR_RACING_OBS_SPEC, ["steer", "accel", "brake"], str(self.dir / "policy_weights.yaml"))
        first = self._eval("a.json")
        self.assertEqual(first, self._eval("b.json"))
        result = json.loads(first)
        self.assertEqual(result["model"], "champion")
        self.assertEqual(result["settings"], {"track": "car_racing", "max_episode_steps": 50})
        self.assertEqual([r["seed"] for r in result["episodes"]], held_out_seeds(2))
        self.assertEqual(result["summary"]["episodes"], 2)
        for key in ("standard_score", "share_at_solved_score", "lap_completion_rate", "lap_time_s"):
            self.assertIn(key, result["summary"])
        with self.assertRaises(SystemExit):
            self._eval("c.json", "--eval-model", "final")

    def test_sb3_final_and_best_models(self):
        try:
            from stable_baselines3 import SAC
        except ImportError as exc:
            raise unittest.SkipTest(f"stable-baselines3 unavailable: {exc}") from exc
        from framework.obs_fingerprint import write_obs_fingerprint
        from framework.sb3_support import NormalizeObsWrapper
        from games.car_racing.env import CarRacingEnv
        from games.car_racing.obs_spec import CAR_RACING_OBS_SPEC

        self._write_params(policy_type="sac", policy_params={"seed": 1}, in_game_episode_s=4.0)
        seen_actions: list = []
        env_step = CarRacingEnv.step

        def _recording_step(env, action):
            seen_actions.append(np.array(action, dtype=np.float32))
            return env_step(env, action)

        patcher = mock.patch.object(CarRacingEnv, "step", _recording_step)
        patcher.start()
        self.addCleanup(patcher.stop)
        env = NormalizeObsWrapper(CarRacingEnv(max_episode_steps=50), CAR_RACING_OBS_SPEC.scales)
        try:
            model = SAC("MlpPolicy", env, seed=1, buffer_size=10, device="cpu", policy_kwargs={"net_arch": [8]})
            model.num_timesteps = 7
            model.save(self.dir / "policy_weights_sb3_checkpoint.zip")
            # As a training run does: a model without this record is read with the former scales (#716).
            write_obs_fingerprint(str(self.dir / "policy_weights.yaml"), CAR_RACING_OBS_SPEC)
        finally:
            env.close()
        with self.assertRaises(SystemExit):  # no best model saved yet
            self._eval("a.json", "--eval-model", "best")
        first = self._eval("a.json")
        self.assertEqual(first, self._eval("b.json"))
        result = json.loads(first)
        self.assertEqual((result["model"], result["num_timesteps"]), ("final", 7))
        self.assertIn("not comparable", result["summary"]["note"])  # 4 s episodes

        # Independent of the evaluation code: the saved model on normalised
        # observations, deterministic.  Stochastic actions or raw observations differ.
        model = SAC.load(self.dir / "policy_weights_sb3_checkpoint.zip", device="cpu")
        expected_actions: list = []
        env = CarRacingEnv(max_episode_steps=200)
        try:
            for row in result["episodes"]:
                obs, _ = env.reset(seed=row["seed"])
                total, done = 0.0, False
                while not done:
                    action, _ = model.predict(obs / CAR_RACING_OBS_SPEC.scales, deterministic=True)
                    expected_actions.append(action)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    done = terminated or truncated
                self.assertAlmostEqual(row["reward"], total)
        finally:
            env.close()
        np.testing.assert_allclose(seen_actions[: len(expected_actions)], expected_actions, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
