"""Unit tests for per-episode termination reason tracking in TMNFEnv.step()."""

import os
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

# tminterface, pywin32, mss and opencv are Windows-only / heavy TMNF deps that
# games.tmnf.env imports at module level.  Stub whichever are missing (only
# then) so this file runs on a plain Linux CI runner; the tests below mock the
# client and never touch the real libraries.
for _name in ("tminterface", "tminterface.client", "tminterface.interface", "tminterface.structs"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
if not hasattr(sys.modules["tminterface.client"], "Client"):
    sys.modules["tminterface.client"].Client = type("Client", (), {})
if not hasattr(sys.modules["tminterface.interface"], "TMInterface"):
    sys.modules["tminterface.interface"].TMInterface = MagicMock
for _name in ("cv2", "win32", "win32.win32gui", "mss"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = MagicMock()

from framework.training import _finish_time_from_info, _task_outcome
from games.tmnf.curiosity import ICM, RND
from games.tmnf.env import TMNFEnv
from games.tmnf.reward import RewardConfig
from games.tmnf.state import Vec3

_MASTER_REWARD_CONFIG = os.path.join(os.path.dirname(__file__), "..", "games", "tmnf", "config", "reward_config.yaml")
_A03_CENTERLINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "games", "tmnf", "tracks", "a03.npy")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_step_state(
    *,
    finished: bool = False,
    done: bool = False,
    track_progress: float = 0.5,
    lateral_offset: float = 0.0,
    ticks_this_step: int = 1,
    race_time_ms: int = 1000,
) -> MagicMock:
    """Build a minimal StepState mock covering all fields read by step()."""
    step = MagicMock()
    step.finished = finished
    step.done = done
    step.ticks_this_step = ticks_this_step
    step.yaw_error = 0.0
    step.race_time_ms = race_time_ms

    sd = MagicMock()
    sd.track_progress = track_progress
    sd.lateral_offset = lateral_offset
    sd.vertical_offset = 0.0
    sd.past_end_m = 0.0
    sd.turning_rate = 0.0
    sd.velocity = Vec3(5.0, 0.0, 0.0)
    sd.angular_velocity = Vec3(0.0, 0.0, 0.0)
    sd.position = Vec3(0.0, 0.0, 0.0)
    sd.rotation = MagicMock()
    sd.rotation.pitch.return_value = 0.0
    sd.rotation.roll.return_value = 0.0
    sd.wheels = [MagicMock(contact=True) for _ in range(4)]
    sd.lookahead = [(0.0, 0.0)] * 3
    step.state_data = sd
    return step


def _make_env(
    crash_threshold_m: float = 10.0,
    max_episode_time_s: float = 60.0,
    auto_respawn_on_finish: bool = False,
    no_progress_patience_ticks: int = 0,
    no_progress_min_ticks: int = 0,
    prev_track_progress: float | None = 0.5,
) -> TMNFEnv:
    """Instantiate TMNFEnv bypassing __init__, wiring only what step() needs."""
    env = TMNFEnv.__new__(TMNFEnv)
    env._reward_config = RewardConfig(
        crash_threshold_m=crash_threshold_m,
        no_progress_patience_ticks=no_progress_patience_ticks,
        no_progress_min_ticks=no_progress_min_ticks,
    )
    # Stub reward computation so MagicMock prev_state fields never reach arithmetic.
    env._reward_calc = MagicMock()
    env._reward_calc.compute.return_value = 0.0
    env._reward_calc.compute_with_components.return_value = (0.0, {})
    env._max_episode_time_s = max_episode_time_s
    env._auto_respawn_on_finish = auto_respawn_on_finish
    env._lidar = None
    env._prev_state = MagicMock()
    env._prev_state.track_progress = prev_track_progress
    env._prev_obs = None
    env._obs_scales = np.ones(21, dtype=np.float32)
    env._elapsed_s = 0.0
    env._prior_laps_s = 0.0
    env._race_clock_ms = 0
    env._stale_ms = 0
    env._clock_moved_s = time.monotonic()
    env._last_step = None
    env._laps_completed = 0
    env._ep_rl_steps = 0
    env._ep_total_ticks = 0
    env._ep_max_window_ticks = 0
    env._ep_max_overrun_ticks = 0
    env._action_window_ticks = 1
    env._total_rl_steps = 0
    env._best_progress = prev_track_progress
    env._ticks_since_progress = 0
    env._ep_reward_components = {}
    env._ep_lateral_sum = 0.0
    env._ep_lateral_count = 0
    env._client = MagicMock()
    env._client.centerline.length_m = 1540.0  # margin: 0.0005 of the track
    env._log_skip_stats = MagicMock()
    return env


def _do_step(env: TMNFEnv, step_state: MagicMock) -> tuple:
    env._client.get_step_state.return_value = step_state
    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)
    dummy_obs = np.zeros(21, dtype=np.float32)
    with patch.object(env, "_build_obs", return_value=dummy_obs):
        return env.step(action)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTerminationReason(unittest.TestCase):
    def test_finish(self):
        env = _make_env()
        step = _make_step_state(finished=True, track_progress=1.0)
        _, _, terminated, truncated, info = _do_step(env, step)
        self.assertEqual(info["termination_reason"], "finish")
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_crash(self):
        env = _make_env(crash_threshold_m=10.0)
        step = _make_step_state(lateral_offset=15.0)
        _, _, terminated, truncated, info = _do_step(env, step)
        self.assertEqual(info["termination_reason"], "crash")
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_hard_crash(self):
        # done=True but lateral offset within threshold (not crashed) and not finished
        env = _make_env(crash_threshold_m=10.0)
        step = _make_step_state(done=True, lateral_offset=0.0)
        _, _, terminated, truncated, info = _do_step(env, step)
        self.assertEqual(info["termination_reason"], "hard_crash")
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_timeout(self):
        # max_episode_time_s=0.0 ensures time_over is True immediately
        env = _make_env(max_episode_time_s=0.0)
        step = _make_step_state()
        _, _, terminated, truncated, info = _do_step(env, step)
        self.assertEqual(info["termination_reason"], "timeout")
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_still_running(self):
        env = _make_env(max_episode_time_s=9999.0)
        step = _make_step_state(track_progress=0.3)
        _, _, terminated, truncated, info = _do_step(env, step)
        self.assertIsNone(info["termination_reason"])
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_finish_takes_priority_over_crash(self):
        env = _make_env(crash_threshold_m=10.0)
        step = _make_step_state(finished=True, track_progress=1.0, lateral_offset=20.0)
        _, _, _, _, info = _do_step(env, step)
        self.assertEqual(info["termination_reason"], "finish")

    def test_reason_key_always_present(self):
        # termination_reason must always be in info, not just on episode end
        env = _make_env(max_episode_time_s=9999.0)
        step = _make_step_state(track_progress=0.1)
        _, _, _, _, info = _do_step(env, step)
        self.assertIn("termination_reason", info)


class TestLapTimes(unittest.TestCase):
    """Lap times survive the auto-respawn on finish (issue #560)."""

    def _finish(self, env: TMNFEnv, race_time_ms: int) -> dict:
        step = _make_step_state(finished=True, track_progress=1.0, race_time_ms=race_time_ms)
        env._client.wait_episode_ready.return_value = _make_step_state(track_progress=0.0)
        return _do_step(env, step)[4]

    def test_best_lap_reaches_the_terminal_info(self):
        env = _make_env(auto_respawn_on_finish=True, max_episode_time_s=9999.0)
        self.assertEqual(self._finish(env, 31_500)["finish_time_s"], 31.5)
        self.assertEqual(self._finish(env, 29_000)["finish_time_s"], 29.0)
        self.assertEqual(self._finish(env, 33_000)["finish_time_s"], 29.0)

        _, _, terminated, _, info = _do_step(env, _make_step_state(lateral_offset=50.0))
        self.assertTrue(terminated)
        self.assertFalse(info["finished"])
        self.assertEqual(info["laps_completed"], 3)
        self.assertEqual(info["finish_time_s"], 29.0)

        self.assertEqual(_finish_time_from_info(info), 29.0)
        self.assertEqual(_task_outcome(info), (1.0, True))

    def test_finish_without_respawn(self):
        env = _make_env()
        self.assertEqual(self._finish(env, 25_000)["finish_time_s"], 25.0)

    def test_no_finish_has_no_time(self):
        env = _make_env(max_episode_time_s=9999.0)
        info = _do_step(env, _make_step_state(lateral_offset=50.0))[4]
        self.assertIsNone(info["finish_time_s"])
        self.assertIsNone(_finish_time_from_info(info))
        self.assertEqual(_task_outcome(info), (0.5, False))


class TestCuriosityObservations(unittest.TestCase):
    def test_reward_gets_scaled_observations(self):
        # Curiosity diverges to NaN on raw observations (issue #575).
        env = _make_env()
        env._obs_scales = np.full(21, 65536.0, dtype=np.float32)
        env._prev_obs = np.full(21, 65536.0, dtype=np.float32)
        raw = np.full(21, -65536.0, dtype=np.float32)
        env._client.get_step_state.return_value = _make_step_state()
        with patch.object(env, "_build_obs", return_value=raw):
            obs = env.step(np.zeros(3, dtype=np.float32))[0]
        info = env._reward_calc.compute_with_components.call_args.kwargs["info"]
        np.testing.assert_array_equal(info["prev_obs"], np.ones(21))
        np.testing.assert_array_equal(info["curr_obs"], -np.ones(21))
        np.testing.assert_array_equal(obs, raw)  # the policy still gets raw values


class TestDefaultCuriosityOff(unittest.TestCase):
    """The shipped TMNF reward config has curiosity off (issue #603)."""

    def _build_env(self, **overrides) -> TMNFEnv:
        with open(_MASTER_REWARD_CONFIG) as f:
            data = {**yaml.safe_load(f), **overrides}
        with (
            patch("games.tmnf.env.RLClient"),
            patch("games.tmnf.env.TMInterface"),
        ):
            return TMNFEnv(reward_config=RewardConfig(**data))

    def _step_components(self, env: TMNFEnv) -> dict:
        state = _make_step_state().state_data
        env._prev_state = state
        env._prev_obs = np.zeros(env.observation_space.shape, dtype=np.float32)
        _, components = env._reward_calc.compute_with_components(
            state,
            state,
            finished=False,
            elapsed_s=0.0,
            info={
                "prev_obs": env._prev_obs,
                "curr_obs": np.ones_like(env._prev_obs),
                "action": np.array([0.5, 1.0, 0.0], dtype=np.float32),
            },
        )
        return components

    def test_master_config_has_curiosity_off(self):
        cfg = RewardConfig.from_yaml(_MASTER_REWARD_CONFIG)
        self.assertEqual(cfg.curiosity_type, "none")
        self.assertEqual(cfg.curiosity_type, RewardConfig().curiosity_type)

    def test_default_env_builds_no_module_and_adds_no_term(self):
        with patch("games.tmnf.curiosity.ICM") as icm, patch("games.tmnf.curiosity.RND") as rnd:
            env = self._build_env()
        icm.assert_not_called()
        rnd.assert_not_called()
        self.assertIsNone(env._reward_calc.curiosity)
        self.assertEqual(self._step_components(env)["curiosity"], 0.0)

    def test_step_passes_no_observations_to_the_reward(self):
        env = _make_env()
        env._reward_calc.curiosity = None
        _do_step(env, _make_step_state())
        info = env._reward_calc.compute_with_components.call_args.kwargs["info"]
        self.assertEqual(set(info), {"accelerating", "lidar_rays"})

    def test_icm_and_rnd_still_work_when_set(self):
        for kind, cls in (("icm", ICM), ("rnd", RND)):
            with self.subTest(kind=kind):
                env = self._build_env(curiosity_type=kind)
                self.assertIsInstance(env._reward_calc.curiosity, cls)
                self.assertGreater(self._step_components(env)["curiosity"], 0.0)


class TestNoProgressTermination(unittest.TestCase):
    """Grace-period crash termination (issue #492)."""

    def test_disabled_by_default(self):
        # no_progress_patience_ticks=0 (default): never fires, even with
        # track_progress stuck across many steps.
        env = _make_env(no_progress_patience_ticks=0, prev_track_progress=0.5)
        for _ in range(10):
            _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.5))
            self.assertFalse(terminated)
            self.assertIsNone(info["termination_reason"])

    def test_fires_after_patience_ticks(self):
        env = _make_env(no_progress_patience_ticks=3, no_progress_min_ticks=0, prev_track_progress=0.5)
        for _ in range(2):
            _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.5))
            self.assertFalse(terminated)
            self.assertIsNone(info["termination_reason"])
        _, _, terminated, truncated, info = _do_step(env, _make_step_state(track_progress=0.5))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["termination_reason"], "no_progress")

    def test_does_not_fire_before_min_ticks(self):
        # patience=1 would fire on the very first stagnant step, but
        # min_ticks=5 gates it until enough episode ticks have elapsed.
        env = _make_env(no_progress_patience_ticks=1, no_progress_min_ticks=5, prev_track_progress=0.5)
        for _ in range(4):
            _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.5, ticks_this_step=1))
            self.assertFalse(terminated)
            self.assertIsNone(info["termination_reason"])
        _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.5, ticks_this_step=1))
        self.assertTrue(terminated)
        self.assertEqual(info["termination_reason"], "no_progress")

    def test_resets_on_progress_delta(self):
        env = _make_env(no_progress_patience_ticks=2, no_progress_min_ticks=0, prev_track_progress=0.5)
        # Stagnant for 1 tick (not enough to fire).
        _, _, terminated, _, _ = _do_step(env, _make_step_state(track_progress=0.5))
        self.assertFalse(terminated)
        # Progress advances — resets the counter.
        _, _, terminated, _, _ = _do_step(env, _make_step_state(track_progress=0.6))
        self.assertFalse(terminated)
        # Stagnant again for only 1 tick since the reset — still shouldn't fire.
        _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.6))
        self.assertFalse(terminated)
        self.assertIsNone(info["termination_reason"])

    def _reasons(self, env: TMNFEnv, progresses: list[float], ticks: int = 1) -> list[str | None]:
        return [
            _do_step(env, _make_step_state(track_progress=p, ticks_this_step=ticks))[4]["termination_reason"]
            for p in progresses
        ]

    def test_rocking_against_a_wall_fires(self):
        # Issue #613: forward steps that only regain lost ground are not progress.
        env = _make_env(no_progress_patience_ticks=6, max_episode_time_s=9999.0, prev_track_progress=0.5)
        reasons = self._reasons(env, [0.497, 0.5, 0.497, 0.5, 0.497, 0.5])
        self.assertEqual(reasons, [None] * 5 + ["no_progress"])

    def test_jitter_under_the_margin_fires(self):
        env = _make_env(no_progress_patience_ticks=3, prev_track_progress=0.5)
        self.assertEqual(self._reasons(env, [0.5002, 0.5, 0.5004])[-1], "no_progress")

    def test_slow_gains_add_up_past_the_margin(self):
        # Each step is under the margin, but they accumulate against the old best.
        env = _make_env(no_progress_patience_ticks=4, prev_track_progress=0.5)
        reasons = self._reasons(env, [0.5 + 0.0002 * i for i in range(1, 21)])
        self.assertEqual(reasons, [None] * 20)

    def test_margin_is_a_distance_on_any_track(self):
        # Gains of 0.5 m stay under the margin, 1 m passes it, whatever the length.
        for length_m in (380.0, 2388.0):
            for gain_m, reason in ((0.5, "no_progress"), (1.0, None)):
                with self.subTest(length_m=length_m, gain_m=gain_m):
                    env = _make_env(no_progress_patience_ticks=1, prev_track_progress=0.5)
                    env._client.centerline.length_m = length_m
                    self.assertEqual(self._reasons(env, [0.5 + gain_m / length_m]), [reason])

    def test_reset_starts_from_the_spawn_progress(self):
        env = _make_env(no_progress_patience_ticks=3, prev_track_progress=0.9)
        env._client.wait_episode_ready.return_value = _make_step_state(track_progress=0.0)
        with patch.object(env, "_build_obs", return_value=np.zeros(21, dtype=np.float32)):
            env.reset()
        self.assertEqual(self._reasons(env, [0.1, 0.2, 0.3, 0.4]), [None] * 4)

    def test_new_lap_starts_over(self):
        env = _make_env(
            no_progress_patience_ticks=3,
            auto_respawn_on_finish=True,
            max_episode_time_s=9999.0,
            prev_track_progress=0.9,
        )
        env._client.wait_episode_ready.return_value = _make_step_state(track_progress=0.0)
        self._reasons(env, [0.9, 0.9])  # two stagnant ticks before the finish
        _do_step(env, _make_step_state(finished=True, track_progress=1.0))
        self.assertEqual(self._reasons(env, [0.1, 0.1, 0.1]), [None] * 3)
        self.assertEqual(self._reasons(env, [0.1]), ["no_progress"])

    def test_countdown_ticks_count(self):
        # The car stands through the countdown, then drives off before the cut.
        env = _make_env(no_progress_patience_ticks=600, no_progress_min_ticks=1000, prev_track_progress=0.0)
        self.assertEqual(self._reasons(env, [0.0] * 4 + [0.001], ticks=100), [None] * 5)
        self.assertEqual(self._reasons(env, [0.001] * 6, ticks=100), [None] * 5 + ["no_progress"])

    def test_crash_takes_priority_over_no_progress(self):
        env = _make_env(
            crash_threshold_m=10.0,
            no_progress_patience_ticks=1,
            no_progress_min_ticks=0,
            prev_track_progress=0.5,
        )
        _, _, terminated, _, info = _do_step(env, _make_step_state(track_progress=0.5, lateral_offset=15.0))
        self.assertTrue(terminated)
        self.assertEqual(info["termination_reason"], "crash")


class TestClose(unittest.TestCase):
    def test_the_message_thread_is_stopped_before_the_client_is_deregistered(self):
        """As in the headless loader: else the request can be overwritten (issue #752)."""
        events: list[str] = []
        env = object.__new__(TMNFEnv)
        env._client = MagicMock()
        env._iface = iface = MagicMock(running=True)
        iface.thread.join.side_effect = lambda **_: events.append(f"joined, running={iface.running}")
        iface.close.side_effect = lambda: events.append("deregister")

        env.close()

        self.assertEqual(events, ["joined, running=False", "deregister"])


class TestDefaultPaths(unittest.TestCase):
    """TMNFEnv's default config and centerline do not depend on the working directory (issue #605)."""

    def test_no_argument_env_uses_shipped_files(self):
        cwd = os.getcwd()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("games.tmnf.env.RLClient") as client_cls,
            patch("games.tmnf.env.TMInterface"),
        ):
            os.chdir(tmp)
            try:
                env = TMNFEnv()
                # samefile raises if the path the env passes on is missing.
                is_a03 = os.path.samefile(client_cls.call_args.args[0], _A03_CENTERLINE)
            finally:
                os.chdir(cwd)
        self.assertEqual(env._reward_config, RewardConfig.from_yaml(_MASTER_REWARD_CONFIG))
        self.assertTrue(is_a03)


if __name__ == "__main__":
    unittest.main()
