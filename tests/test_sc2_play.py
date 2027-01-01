"""Tests for the SC2 human-vs-AI play mode.

PySC2 is not required; SC2Client is mocked throughout.
"""

import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from games.sc2.obs_spec import BASE_OBS_DIM

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fake_obs(dim: int = BASE_OBS_DIM) -> np.ndarray:
    return np.zeros(dim, dtype=np.float32)


def _make_fake_info(done: bool = False, outcome: float | None = None) -> dict:
    return {
        "score": 42.0,
        "prev_score": 0.0,
        "minerals": 50.0,
        "vespene": 0.0,
        "prev_minerals": 0.0,
        "prev_vespene": 0.0,
        "food_used": 12.0,
        "food_cap": 15.0,
        "army_count": 4.0,
        "player_outcome": outcome,
        "is_last": done,
        "game_loop": 500.0,
    }


# ---------------------------------------------------------------------------
# _load_champion_policy
# ---------------------------------------------------------------------------


class TestLoadChampionPolicy(unittest.TestCase):
    def test_missing_weights_file_raises(self):
        from games.sc2.play import _load_champion_policy

        with self.assertRaises(SystemExit):
            _load_champion_policy("/nonexistent/path/policy_weights.yaml", "MoveToBeacon")

    def test_loads_sc2_multi_head_policy_for_sc2_genetic(self):
        """sc2_genetic champion is saved in SC2MultiHeadLinearPolicy format."""
        from games.sc2.play import _load_champion_policy
        from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

        # Write a minimal sc2_genetic champion YAML (keys follow to_cfg() format).
        cfg = {"policy_type": "sc2_genetic"}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            policy = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(policy, SC2MultiHeadLinearPolicy)
        finally:
            os.unlink(tmp)

    def test_sc2_genetic_loads_correct_weights(self):
        """Weights written by SC2MultiHeadLinearPolicy.save() round-trip correctly."""
        from games.sc2.obs_spec import SC2_MINIGAME_OBS_SPEC
        from games.sc2.play import _load_champion_policy
        from games.sc2.sc2_policies import SC2MultiHeadLinearPolicy

        obs_spec = SC2_MINIGAME_OBS_SPEC
        original = SC2MultiHeadLinearPolicy(obs_spec)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            tmp = f.name

        try:
            original.save(tmp)
            loaded = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(loaded, SC2MultiHeadLinearPolicy)
            np.testing.assert_array_almost_equal(original._fn_weights, loaded._fn_weights)
            np.testing.assert_array_almost_equal(original._sp_weights, loaded._sp_weights)
        finally:
            os.unlink(tmp)

    def test_loads_sc2_neural_dqn_policy(self):
        from games.sc2.play import _load_champion_policy
        from games.sc2.sc2_policies import SC2NeuralDQNPolicy

        cfg = {"policy_type": "sc2_neural_dqn", "hidden_sizes": [16]}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            policy = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(policy, SC2NeuralDQNPolicy)
        finally:
            os.unlink(tmp)

    def test_loads_sc2_reinforce_policy(self):
        from games.sc2.play import _load_champion_policy
        from games.sc2.sc2_policies import SC2REINFORCEPolicy

        cfg = {"policy_type": "sc2_reinforce", "hidden_sizes": [16]}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            policy = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(policy, SC2REINFORCEPolicy)
            # Play and eval click at the mean.
            self.assertFalse(policy.spatial_sampling)
        finally:
            os.unlink(tmp)

    def test_loads_sc2_lstm_policy(self):
        from games.sc2.obs_spec import get_spec
        from games.sc2.play import _load_champion_policy
        from games.sc2.sc2_policies import SC2LSTMPolicy

        obs_spec = get_spec("MoveToBeacon")
        proto = SC2LSTMPolicy(obs_spec=obs_spec, hidden_size=8)
        cfg = proto.to_cfg()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            policy = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(policy, SC2LSTMPolicy)
        finally:
            os.unlink(tmp)

    def test_bare_reinforce_with_legacy_weights_raises(self):
        from games.sc2.play import _load_champion_policy

        cfg = {
            "policy_type": "reinforce",
            "hidden_sizes": [16],
            "weights": [[0.0]],
            "biases": [[0.0]],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            with self.assertRaises(SystemExit):
                _load_champion_policy(tmp, "MoveToBeacon")
        finally:
            os.unlink(tmp)

    def test_bare_lstm_with_legacy_weights_raises(self):
        from games.sc2.play import _load_champion_policy

        cfg = {
            "policy_type": "lstm",
            "hidden_size": 8,
            "W_fn": [0.0],
            "W_x": [0.0],
            "W_y": [0.0],
            "W_queue": [0.0],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg, f)
            tmp = f.name

        try:
            with self.assertRaises(SystemExit):
                _load_champion_policy(tmp, "MoveToBeacon")
        finally:
            os.unlink(tmp)

    def test_cmaes_no_policy_type_key_loads_sc2_linear_policy(self):
        """CMA-ES champion files have no policy_type key — detected by key structure."""
        from games.sc2.obs_spec import get_spec
        from games.sc2.play import _load_champion_policy
        from games.sc2.policies import SC2LinearPolicy

        obs_spec = get_spec("MoveToBeacon")
        head_names = ["fn_idx", "x", "y", "queue"]
        original = SC2LinearPolicy(obs_spec, head_names)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            tmp = f.name

        try:
            original.save(tmp)
            policy = _load_champion_policy(tmp, "MoveToBeacon")
            self.assertIsInstance(policy, SC2LinearPolicy)
            np.testing.assert_array_almost_equal(original.to_flat(), policy.to_flat())
        finally:
            os.unlink(tmp)

    def test_unloadable_champion_is_refused(self):
        """Never a zero-weight linear policy under another policy's name (PR #676 review)."""
        from games.sc2.play import _load_champion_policy

        for cfg in (
            {"policy_type": "cmaes"},  # no weights
            {"policy_type": "mcts", "n_bins": 3},
            {"policy_type": "a_new_policy", "fn_idx_0_weights": {}},
            {},
        ):
            with self.subTest(cfg=cfg), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "policy_weights.yaml")
                with open(path, "w") as f:
                    yaml.dump(cfg, f)
                with self.assertRaisesRegex(SystemExit, "Cannot load"):
                    _load_champion_policy(path, "MoveToBeacon")

    def test_every_sc2_policy_type_loads_as_itself_or_is_refused(self):
        import games.sc2.cnn_policy
        import games.sc2.sc2_policies  # noqa: F401 — registers the other sc2_* policies
        from framework.game_adapter import GAME_ADAPTERS
        from framework.policies import POLICY_REGISTRY
        from games.sc2.actions import DISCRETE_ACTIONS
        from games.sc2.obs_spec import get_spec
        from games.sc2.play import _load_champion_policy

        GAME_ADAPTERS["sc2"]()  # registers which framework policies refuse sc2
        expected = {
            "sc2_genetic": "SC2MultiHeadLinearPolicy",
            "sc2_cmaes": "SC2MultiHeadLinearPolicy",
            "sc2_hierarchical": "SC2HierarchicalLinearPolicy",
            "sc2_neural_net": "SC2NeuralNetPolicy",
            "sc2_reinforce": "SC2REINFORCEPolicy",
            "sc2_lstm": "SC2LSTMPolicy",
            "sc2_neural_dqn": "SC2NeuralDQNPolicy",
            "epsilon_greedy": "EpsilonGreedyPolicy",
            "ucb_q": "UCBQPolicy",
            "sc2_cnn": None,  # .npz champion: refused
        }
        registered = {n for n, c in POLICY_REGISTRY.items() if c.compatible_with("sc2")[0]}
        self.assertLessEqual(registered, set(expected))  # a new SC2 policy needs a loader entry

        for policy_type, class_name in expected.items():
            with self.subTest(policy_type=policy_type), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "policy_weights.yaml")
                policy = POLICY_REGISTRY[policy_type].make(
                    obs_spec=get_spec("MoveToBeacon"),
                    head_names=["fn_idx", "x", "y", "queue"],
                    discrete_actions=DISCRETE_ACTIONS,
                    weights_file=path,
                    policy_params={"_n_channels": 1} if policy_type == "sc2_cnn" else {},
                    re_initialize=True,
                )
                if policy_type in ("sc2_cmaes", "sc2_lstm", "sc2_cnn"):
                    policy.update_distribution([float(i) for i in range(len(policy.sample_population()))])
                elif policy_type in ("sc2_genetic", "sc2_hierarchical"):
                    policy.evaluate_and_evolve([float(i) for i in range(len(policy.population))])
                policy.save(path)
                if class_name is None:
                    with self.assertRaisesRegex(SystemExit, "cannot load"):
                        _load_champion_policy(path, "MoveToBeacon")
                else:
                    self.assertEqual(type(_load_champion_policy(path, "MoveToBeacon")).__name__, class_name)

    def test_q_table_champion_plays_its_table_greedily(self):
        from framework.policies import EpsilonGreedyPolicy, UCBQPolicy
        from games.sc2.actions import DISCRETE_ACTIONS
        from games.sc2.obs_spec import get_spec
        from games.sc2.play import _load_champion_policy

        spec = get_spec("MoveToBeacon")
        obs = np.ones(spec.dim, dtype=np.float32)
        for cls in (EpsilonGreedyPolicy, UCBQPolicy):
            with self.subTest(cls=cls.__name__), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "policy_weights.yaml")
                saved = cls(spec, DISCRETE_ACTIONS, n_bins=5)
                saved.update(obs, DISCRETE_ACTIONS[7], 1.0, obs, True)
                saved.save(path)
                policy = _load_champion_policy(path, "MoveToBeacon")
                np.testing.assert_array_equal(policy(obs), DISCRETE_ACTIONS[7])
                self.assertEqual(policy.eval_unseen_counts, (0, 1))

                os.remove(os.path.join(d, "policy_weights_qtable.npz"))
                with self.assertRaisesRegex(SystemExit, "No Q-table"):
                    _load_champion_policy(path, "MoveToBeacon")

    def test_play_states_the_action_selection(self):
        from games.sc2.adapter import SC2Adapter
        from games.sc2.obs_spec import get_spec
        from games.sc2.play import play_sc2
        from games.sc2.sc2_policies import SC2NeuralDQNPolicy

        with tempfile.TemporaryDirectory() as d:
            SC2NeuralDQNPolicy(get_spec("MoveToBeacon"), hidden_sizes=[4]).save(os.path.join(d, "policy_weights.yaml"))
            with (
                patch.object(SC2Adapter, "experiment_dir", return_value=d),
                patch("games.sc2.play.SC2Client"),
                patch("games.sc2.play._run_episode"),
                patch("sys.stdout", new_callable=io.StringIO) as out,
            ):
                play_sc2("x", MagicMock(track=None))
        self.assertIn("Actions: greedy (epsilon 0", out.getvalue())


# ---------------------------------------------------------------------------
# _print_summary
# ---------------------------------------------------------------------------


class TestPrintSummary(unittest.TestCase):
    def _call(self, info: dict, step_count: int = 10) -> None:
        from games.sc2.play import _print_summary

        _print_summary(info, step_count)

    def test_win_outcome(self):
        info = _make_fake_info(done=True, outcome=1.0)
        self._call(info)  # should not raise

    def test_loss_outcome(self):
        info = _make_fake_info(done=True, outcome=-1.0)
        self._call(info)

    def test_draw_outcome(self):
        info = _make_fake_info(done=True, outcome=0.0)
        self._call(info)

    def test_no_outcome(self):
        info = _make_fake_info(done=False, outcome=None)
        self._call(info)


# ---------------------------------------------------------------------------
# _run_episode
# ---------------------------------------------------------------------------


class TestRunEpisode(unittest.TestCase):
    def _make_client(self, n_steps: int = 3) -> MagicMock:
        """Return a mock SC2Client that runs for *n_steps* then terminates."""
        client = MagicMock()
        obs = _make_fake_obs()
        info_mid = _make_fake_info(done=False)
        info_last = _make_fake_info(done=True, outcome=1.0)

        client.reset.return_value = (obs, info_mid)

        step_returns = [(obs, 0.1, False, info_mid)] * (n_steps - 1) + [(obs, 1.0, True, info_last)]
        client.step.side_effect = step_returns
        return client

    def _make_policy(self) -> MagicMock:
        policy = MagicMock()
        policy.return_value = np.zeros(4, dtype=np.float32)
        return policy

    def test_episode_calls_policy_each_step(self):
        from games.sc2.play import _run_episode

        client = self._make_client(n_steps=4)
        policy = self._make_policy()
        _run_episode(client, policy)
        self.assertEqual(policy.call_count, 4)

    def test_episode_calls_client_step_until_done(self):
        from games.sc2.play import _run_episode

        client = self._make_client(n_steps=3)
        policy = self._make_policy()
        _run_episode(client, policy)
        self.assertEqual(client.step.call_count, 3)

    def test_episode_calls_on_episode_start_and_end(self):
        from games.sc2.play import _run_episode

        client = self._make_client(n_steps=2)
        policy = self._make_policy()
        policy.on_episode_start = MagicMock()
        policy.on_episode_end = MagicMock()
        _run_episode(client, policy)
        policy.on_episode_start.assert_called_once()
        policy.on_episode_end.assert_called_once()

    def test_episode_works_without_lifecycle_hooks(self):
        """Policies that lack on_episode_start/end should not crash."""
        from games.sc2.play import _run_episode

        class _SimplePolicy:
            def __call__(self, obs):
                return np.zeros(4, dtype=np.float32)

        client = self._make_client(n_steps=1)
        _run_episode(client, _SimplePolicy())  # must not raise AttributeError


# ---------------------------------------------------------------------------
# SC2Client play_mode flag
# ---------------------------------------------------------------------------


class TestSC2ClientPlayMode(unittest.TestCase):
    def test_client_stores_play_mode_flag(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon", play_mode=True)
        self.assertTrue(client._play_mode)

    def test_client_default_play_mode_false(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon")
        self.assertFalse(client._play_mode)

    @patch("games.sc2.client.SC2Client._make_sc2_env")
    def test_make_sc2_env_called_lazily_on_reset(self, mock_make):
        """_make_sc2_env must not be called at __init__, only on first reset."""
        from games.sc2.client import SC2Client

        def _fake_env():
            env = MagicMock()
            env.reset.return_value = [MagicMock()]
            return env

        mock_make.side_effect = _fake_env

        client = SC2Client(map_name="MoveToBeacon", play_mode=True)
        mock_make.assert_not_called()

        with patch.object(
            client,
            "_timestep_to_obs_info",
            return_value=(np.zeros(BASE_OBS_DIM, dtype=np.float32), {}),
        ):
            client.reset()

        mock_make.assert_called_once()


# ---------------------------------------------------------------------------
# game_loop in info dict
# ---------------------------------------------------------------------------


class TestGameLoopInInfo(unittest.TestCase):
    def test_game_loop_present_in_minigame_info(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon")

        class _FakeOb:
            def get(self, key, default=None):
                return None

            def __getitem__(self, key):
                raise KeyError(key)

        class _FakeTimestep:
            observation = _FakeOb()
            reward = 0.0

            def last(self):
                return False

        _, info = client._timestep_to_obs_info(_FakeTimestep())
        self.assertIn("game_loop", info)
        self.assertIsInstance(info["game_loop"], float)

    def test_game_loop_value_extracted_from_obs(self):
        from games.sc2.client import SC2Client

        client = SC2Client(map_name="MoveToBeacon")

        gl_arr = np.array([1234], dtype=np.int32)

        class _FakeOb:
            def get(self, key, default=None):
                return None

            def __getitem__(self, key):
                if key == "game_loop":
                    return gl_arr
                raise KeyError(key)

        class _FakeTimestep:
            observation = _FakeOb()
            reward = 0.0

            def last(self):
                return False

        _, info = client._timestep_to_obs_info(_FakeTimestep())
        self.assertEqual(info["game_loop"], 1234.0)


if __name__ == "__main__":
    unittest.main()
