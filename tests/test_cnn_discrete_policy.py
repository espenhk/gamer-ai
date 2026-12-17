"""Tests for the Discrete(N) CNN policy (``cnn_discrete``) in framework/cnn_policy.py."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from framework.cnn_policy import CNNDiscreteEvolutionPolicy, DiscreteCNNModel
from framework.obs_spec import ObsDim, ObsSpec
from framework.policies import POLICY_REGISTRY

_SPEC = ObsSpec([ObsDim("a", 1.0, "a"), ObsDim("b", 10.0, "b")])
_ACTIONS = np.arange(5, dtype=np.float32).reshape(-1, 1)
_BB = dict(conv1_out=2, conv2_out=3, pool_h=2, pool_w=2, fc_dim=4)


def _obs(c=2, h=12, w=12, seed=0):
    rng = np.random.default_rng(seed)
    return {"flat": np.array([0.5, 3.0], dtype=np.float32), "spatial": rng.random((c, h, w)).astype(np.float32)}


class TestDiscreteCNNModel(unittest.TestCase):
    def _model(self, seed=1):
        return DiscreteCNNModel(2, _SPEC, _ACTIONS, seed=seed, **_BB)

    def test_returns_a_row_of_discrete_actions(self):
        a = self._model()(_obs())
        self.assertEqual(a.shape, (1,))
        self.assertEqual(a.dtype, np.float32)
        self.assertIn(float(a[0]), set(range(5)))

    def test_returned_action_is_a_copy(self):
        m = self._model()
        a = m(_obs())
        a[0] = 99.0
        self.assertLess(float(m(_obs())[0]), 5)

    def test_flat_dim_has_one_logit_per_action(self):
        m = self._model()
        self.assertEqual(m._n_outputs, 5)
        self.assertEqual(m.to_flat().shape[0], m.flat_dim)

    def test_with_flat_preserves_type_actions_and_roundtrips(self):
        m = self._model()
        m2 = m.with_flat(m.to_flat())
        self.assertIsInstance(m2, DiscreteCNNModel)
        np.testing.assert_array_equal(m2._actions, _ACTIONS)
        np.testing.assert_array_equal(m2(_obs()), m(_obs()))

    def test_argmax_follows_head_bias(self):
        m = self._model()
        m.W_out[:] = 0.0
        m.b_out[:] = 0.0
        m.b_out[3] = 5.0
        self.assertEqual(float(m(_obs())[0]), 3.0)

    def test_non_dict_obs_raises(self):
        with self.assertRaises(TypeError):
            self._model()(np.zeros(3, dtype=np.float32))

    def test_bad_action_table_rejected(self):
        with self.assertRaises(ValueError):
            DiscreteCNNModel(2, _SPEC, np.zeros((1, 1), dtype=np.float32))


class TestCNNDiscreteEvolutionPolicy(unittest.TestCase):
    def _policy(self, **kw):
        return CNNDiscreteEvolutionPolicy(2, _SPEC, _ACTIONS, population_size=4, seed=0, **_BB, **kw)

    def test_registered(self):
        self.assertIs(POLICY_REGISTRY["cnn_discrete"], CNNDiscreteEvolutionPolicy)
        self.assertEqual(CNNDiscreteEvolutionPolicy.LOOP_TYPE, "cmaes")

    def test_cnn_registered_at_framework_load(self):
        # Regression: "cnn" used to register only after games.sc2 was imported.
        self.assertIn("cnn", POLICY_REGISTRY)

    def test_compatibility(self):
        from framework.game_adapter import GAME_ADAPTERS  # noqa: PLC0415

        GAME_ADAPTERS["vizdoom"]()  # importing the adapter registers it as a pixel game
        self.assertTrue(CNNDiscreteEvolutionPolicy.compatible_with("vizdoom")[0])
        self.assertFalse(CNNDiscreteEvolutionPolicy.compatible_with("sc2")[0])

    def test_flat_obs_games_rejected_with_hint_naming_supported_games(self):
        from framework.game_adapter import GAME_ADAPTERS  # noqa: PLC0415
        from framework.training import _make_policy  # noqa: PLC0415

        GAME_ADAPTERS["vizdoom"]()
        for game in ("tmnf", "atari", "car_racing"):
            for cls in (CNNDiscreteEvolutionPolicy, POLICY_REGISTRY["cnn"]):
                ok, hint = cls.compatible_with(game)
                self.assertFalse(ok, game)
                self.assertIn("vizdoom", hint)
        with self.assertRaises(ValueError) as ctx:
            _make_policy(
                "cnn_discrete",
                obs_spec=_SPEC,
                head_names=["action"],
                discrete_actions=_ACTIONS,
                weights_file="/tmp/none.yaml",
                policy_params={"_n_channels": 2},
                re_initialize=True,
                game_name="atari",
            )
        self.assertIn("vizdoom", str(ctx.exception))

    def test_valid_params_exclude_n_outputs(self):
        self.assertNotIn("n_outputs", CNNDiscreteEvolutionPolicy.VALID_POLICY_PARAMS)
        self.assertIn("conv1_out", CNNDiscreteEvolutionPolicy.VALID_POLICY_PARAMS)

    def test_es_generation_yields_discrete_champion(self):
        p = self._policy()
        pop = p.sample_population()
        self.assertEqual(len(pop), 4)
        self.assertTrue(all(isinstance(m, DiscreteCNNModel) for m in pop))
        self.assertTrue(p.update_distribution([0.0, 1.0, 2.0, 3.0]))
        self.assertIn(float(p(_obs())[0]), set(range(5)))

    def test_to_cfg_policy_type(self):
        self.assertEqual(self._policy().to_cfg()["policy_type"], "cnn_discrete")

    def test_save_load_roundtrip_via_make(self):
        p = self._policy()
        p.sample_population()
        p.update_distribution([0.0, 1.0, 2.0, 3.0])
        with tempfile.TemporaryDirectory() as d:
            wf = os.path.join(d, "policy_weights.yaml")
            p.save(wf)
            p.save_trainer_state(os.path.join(d, "trainer_state.npz"))
            q = CNNDiscreteEvolutionPolicy.make(
                obs_spec=_SPEC,
                head_names=["action"],
                discrete_actions=_ACTIONS,
                weights_file=wf,
                policy_params={"_n_channels": 2, "population_size": 4, **_BB},
                re_initialize=False,
            )
            np.testing.assert_array_equal(q(_obs()), p(_obs()))

    def test_make_requires_channels(self):
        with self.assertRaises(ValueError):
            CNNDiscreteEvolutionPolicy.make(
                obs_spec=_SPEC,
                head_names=["action"],
                discrete_actions=_ACTIONS,
                weights_file="/tmp/none.yaml",
                policy_params={},
                re_initialize=True,
            )


if __name__ == "__main__":
    unittest.main()
