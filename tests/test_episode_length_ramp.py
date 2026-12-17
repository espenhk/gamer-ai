"""Regression tests: rewards from different ramped episode lengths must not be compared.

``_scaled_episode_time`` ramps the episode length 25% -> 50% -> 75% -> 100%.  The
fake envs below return a reward proportional to the current episode length, so
an early (short) champion is unbeatable at a longer length unless the loop
re-baselines when the length changes.
"""

import os
import tempfile
import unittest

import numpy as np

from framework.training import (
    _BaselineLength,
    _greedy_loop,
    _greedy_loop_cmaes,
    _greedy_loop_genetic,
    _greedy_loop_q_learning,
)
from games.tmnf.obs_spec import BASE_OBS_DIM

FULL_S = 100.0


class _LengthEnv:
    """Single-step episodes; reward = limit * (action[0] - 2), always negative.

    A longer episode therefore scores *worse* for the same policy, so a champion
    measured at 25 % length cannot be beaten at 100 % length by raw comparison.
    ``limit=None`` models an env without an adjustable limit (no ramp).
    """

    def __init__(self, limit=FULL_S, reward_fn=None) -> None:
        self._limit = limit
        self._reward_fn = reward_fn or (lambda limit, action: limit * (float(action[0]) - 2.0))
        self.resets = 0

    def reset(self):
        self.resets += 1
        return np.zeros(BASE_OBS_DIM, dtype=np.float32), {}

    def step(self, action):
        scale = 1.0 if self._limit is None else self._limit
        info = {"track_progress": 0.5, "laps_completed": 0, "pos_x": 0.0, "pos_z": 0.0}
        return np.zeros(BASE_OBS_DIM, dtype=np.float32), self._reward_fn(scale, action), True, False, info

    def get_episode_time_limit(self):
        return self._limit

    def set_episode_time_limit(self, value):
        self._limit = value

    def close(self):
        pass


class _ChainPolicy:
    """Non-linear hill-climbing stub: every mutation is a strictly better policy."""

    def __init__(self, q: float = 0.0) -> None:
        self.q = q

    def mutated(self, scale=None, share=None):
        return _ChainPolicy(self.q + 0.01)

    def __call__(self, obs):
        return np.array([self.q, 0.0, 0.0], dtype=np.float32)

    def update(self, *_, **__):
        pass

    def on_episode_start(self, **_):
        pass

    def on_episode_end(self):
        pass

    def save(self, path):
        with open(path, "w") as f:
            f.write("{}\n")

    def save_trainer_state(self, path):
        pass

    def to_cfg(self):
        return {}


def _tmp_weights():
    f = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False)
    f.close()
    return f.name


class TestBaselineLength(unittest.TestCase):
    def test_stale_only_on_change(self):
        b = _BaselineLength(100.0)
        self.assertTrue(b.stale(25.0))
        self.assertFalse(b.stale(25.0))
        self.assertTrue(b.stale(50.0))

    def test_none_never_stale(self):
        self.assertFalse(_BaselineLength(None).stale(25.0))
        self.assertFalse(_BaselineLength(100.0).stale(None))


class TestHillClimbRamp(unittest.TestCase):
    def _run(self, env, best_reward=float("-inf"), n_sims=8):
        wf = _tmp_weights()
        try:
            return _greedy_loop(
                env=env,
                policy=_ChainPolicy(),
                n_sims=n_sims,
                mutation_scale=0.1,
                weights_file=wf,
                best_reward=best_reward,
                adaptive_mutation=False,
            )
        finally:
            os.unlink(wf)

    def test_every_length_stage_can_improve(self):
        """Without re-baselining, only the 25 % stage could ever improve (the bug)."""
        env = _LengthEnv()
        loop = self._run(env)
        stages = {1: [1, 2], 2: [3, 4], 3: [5, 6], 4: [7, 8]}
        for stage, sims in stages.items():
            improved = [s.improved for s in loop.greedy_sims if s.sim in sims]
            self.assertTrue(any(improved), f"stage {stage} never improved: {improved}")

    def test_final_best_reward_measured_at_full_length(self):
        env = _LengthEnv()
        loop = self._run(env)
        # chain policy q is in (0, 0.1) so full-length reward is ~ -FULL_S * 2 (not ~ -25 * 2).
        self.assertLess(loop.best_reward, -FULL_S * 1.8)

    def test_one_extra_episode_per_length_change(self):
        env = _LengthEnv()
        self._run(env, n_sims=8)
        # No incumbent at the start (-inf) -> re-evaluated only at the 3 later ramp steps.
        self.assertEqual(env.resets, 8 + 3)

    def test_incumbent_from_cold_start_is_rebaselined_at_first_stage(self):
        """A finite best_reward comes from full-length episodes; sim 1 runs at 25 %."""
        env = _LengthEnv()
        self._run(env, best_reward=-1000.0, n_sims=8)
        self.assertEqual(env.resets, 8 + 4)

    def test_no_ramp_behaviour_unchanged(self):
        """Env without an adjustable limit: no re-evaluation, one episode per sim."""
        env = _LengthEnv(limit=None)
        loop = self._run(env, best_reward=-1000.0, n_sims=8)
        self.assertEqual(env.resets, 8)
        self.assertEqual(len(loop.greedy_sims), 8)
        self.assertTrue(all(s.improved for s in loop.greedy_sims))


class TestMirroredEsRamp(unittest.TestCase):
    """The WeightedLinearPolicy branch of `_greedy_loop` (mirrored-perturbation ES)."""

    def _run(self, env, n_sims=8, best_reward=float("-inf")):
        from helpers import make_wlp

        wf = _tmp_weights()
        try:
            return _greedy_loop(
                env=env,
                policy=make_wlp(),
                n_sims=n_sims,
                mutation_scale=0.1,
                weights_file=wf,
                best_reward=best_reward,
                adaptive_mutation=False,
            )
        finally:
            os.unlink(wf)

    def test_incumbent_rescored_at_each_length_change(self):
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        loop = self._run(env)
        # 2 episodes per sim + one incumbent re-score at each of the 3 later ramp steps.
        self.assertEqual(env.resets, 8 * 2 + 3)
        self.assertEqual(loop.best_reward, -FULL_S)  # bar measured at full length, not -25
        self.assertEqual(len(loop.greedy_sims), 8)

    def test_cold_start_baseline_rescored_at_sim_one(self):
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        self._run(env, best_reward=-1000.0)
        self.assertEqual(env.resets, 8 * 2 + 4)

    def test_no_ramp_unchanged(self):
        env = _LengthEnv(limit=None, reward_fn=lambda limit, action: -5.0)
        loop = self._run(env, best_reward=-1000.0)
        self.assertEqual(env.resets, 8 * 2)
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1])


class TestQLearningRamp(unittest.TestCase):
    def test_baseline_reset_at_each_length_change(self):
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        wf = _tmp_weights()
        try:
            loop = _greedy_loop_q_learning(env=env, policy=_ChainPolicy(), n_episodes=8, weights_file=wf)
        finally:
            os.unlink(wf)
        # Each stage is 2 episodes; the first of each stage re-establishes the baseline.
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1, 3, 5, 7])
        self.assertEqual(env.resets, 8)  # zero extra episodes

    def test_no_ramp_behaviour_unchanged(self):
        env = _LengthEnv(limit=None, reward_fn=lambda limit, action: -5.0)
        wf = _tmp_weights()
        try:
            loop = _greedy_loop_q_learning(env=env, policy=_ChainPolicy(), n_episodes=8, weights_file=wf)
        finally:
            os.unlink(wf)
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1])


class TestPopulationRamp(unittest.TestCase):
    def test_genetic_champion_rescored(self):
        from games.tmnf.policies import GeneticPolicy

        gp = GeneticPolicy(population_size=3, elite_k=1, mutation_scale=0.1)
        gp.initialize_random()
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        wf = _tmp_weights()
        try:
            loop = _greedy_loop_genetic(env=env, policy=gp, n_generations=8, weights_file=wf, adaptive_mutation=False)
        finally:
            os.unlink(wf)
        # Equal-scoring offspring never beat the re-scored champion: only gen 1 improves.
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1])
        self.assertEqual(gp.champion_reward, -FULL_S)  # bar was re-scored at full length
        self.assertEqual(loop.best_reward, -FULL_S)
        self.assertEqual(env.resets, 8 * 3 + 3)  # one champion re-score per ramp step

    def test_genetic_no_ramp_unchanged(self):
        from games.tmnf.policies import GeneticPolicy

        gp = GeneticPolicy(population_size=3, elite_k=1, mutation_scale=0.1)
        gp.initialize_random()
        env = _LengthEnv(limit=None, reward_fn=lambda limit, action: -5.0)
        wf = _tmp_weights()
        try:
            loop = _greedy_loop_genetic(env=env, policy=gp, n_generations=8, weights_file=wf, adaptive_mutation=False)
        finally:
            os.unlink(wf)
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1])

    def test_cmaes_champion_rescored(self):
        from test_cmaes_policy import _make_tmnf_policy

        policy = _make_tmnf_policy(population_size=4, initial_sigma=0.3)
        policy.initialize_random()
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        wf = _tmp_weights()
        try:
            loop = _greedy_loop_cmaes(env=env, policy=policy, n_generations=8, weights_file=wf)
        finally:
            os.unlink(wf)
        self.assertEqual([s.sim for s in loop.greedy_sims if s.improved], [1])
        self.assertEqual(policy.champion_reward, -FULL_S)
        self.assertEqual(env.resets, 8 * 4 + 3)
        self.assertEqual(len(loop.greedy_sims), 8)  # re-score episodes are not sims

    def test_cmaes_champion_and_weights_survive_worse_generation(self):
        """A ramp step must not replace the champion with a worse offspring."""
        from test_cmaes_policy import _make_tmnf_policy

        policy = _make_tmnf_policy(population_size=4, initial_sigma=0.3)
        policy.initialize_random()
        # eps 1-4 (gen 1): one good episode -> champion -1.  eps 5-8 (gen 2): worse.
        # ep 9 = champion re-score at the 50 % length: -2.  Everything after: -50.
        seq = [-1.0, -10.0, -10.0, -10.0] + [-10.0] * 4 + [-2.0]
        counter = {"n": 0}

        def reward_fn(limit, action):
            r = seq[counter["n"]] if counter["n"] < len(seq) else -50.0
            counter["n"] += 1
            return r

        env = _LengthEnv(reward_fn=reward_fn)
        wf = _tmp_weights()
        snap = {}
        orig = policy.update_distribution
        calls = {"n": 0}

        def wrapped(rewards):
            calls["n"] += 1
            if calls["n"] == 2:  # before gen 2's result is saved: gen 1's file + champion
                snap["champ"] = policy._champion
                with open(wf) as f:
                    snap["file"] = f.read()
            return orig(rewards)

        policy.update_distribution = wrapped
        try:
            _greedy_loop_cmaes(env=env, policy=policy, n_generations=8, weights_file=wf)
            with open(wf) as f:
                final_file = f.read()
        finally:
            os.unlink(wf)
        self.assertIs(policy._champion, snap["champ"])
        self.assertEqual(final_file, snap["file"])
        self.assertLessEqual(policy.champion_reward, -2.0)

    def test_no_rescore_at_first_step_without_champion(self):
        """Gen 1 changes the length 100 -> 25 with champion reward -inf: no extra episode."""
        from games.tmnf.policies import GeneticPolicy

        gp = GeneticPolicy(population_size=3, elite_k=1, mutation_scale=0.1)
        gp.initialize_random()
        env = _LengthEnv(reward_fn=lambda limit, action: -limit)
        resets_after_gen1 = []
        orig = gp.evaluate_and_evolve

        def wrapped(rewards):
            if not resets_after_gen1:
                resets_after_gen1.append(env.resets)
            return orig(rewards)

        gp.evaluate_and_evolve = wrapped
        wf = _tmp_weights()
        try:
            _greedy_loop_genetic(env=env, policy=gp, n_generations=8, weights_file=wf, adaptive_mutation=False)
        finally:
            os.unlink(wf)
        self.assertEqual(resets_after_gen1, [3])  # exactly the population, no re-score

    def test_cmaes_parallel_path_rescores_champion_via_evaluator(self):
        """Parallel path: one single-candidate `[champion]` call per ramp step, before that batch."""
        import types

        from test_cmaes_policy import _make_tmnf_policy

        from framework.parallel_eval import EpisodeResult

        policy = _make_tmnf_policy(population_size=4, initial_sigma=0.3)
        policy.initialize_random()
        calls = []  # (n_candidates, episode_time_limit_s, flat_weights of first candidate, champion flat)

        def evaluate(candidates, *, warmup_action=None, warmup_steps=0, episode_time_limit_s=None):
            champ = policy._champion
            calls.append(
                (
                    len(candidates),
                    episode_time_limit_s,
                    np.array(candidates[0].flat_weights),
                    None if champ is None else np.array(champ.to_flat()),
                )
            )
            return [
                EpisodeResult(
                    individual_idx=c.individual_idx,
                    reward=-episode_time_limit_s,
                    info={},
                    trace=None,
                    total_steps=1,
                )
                for c in candidates
            ]

        evaluator = types.SimpleNamespace(n_workers=2, evaluate=evaluate)
        env = _LengthEnv()
        wf = _tmp_weights()
        try:
            _greedy_loop_cmaes(env=env, policy=policy, n_generations=8, weights_file=wf, evaluator=evaluator)
        finally:
            os.unlink(wf)
        self.assertEqual(env.resets, 0)  # no episodes on the main env
        self.assertEqual([c[0] for c in calls], [4, 4, 1, 4, 4, 1, 4, 4, 1, 4, 4])
        singles = [c for c in calls if c[0] == 1]
        self.assertEqual([c[1] for c in singles], [50.0, 75.0, 100.0])
        for _, _, cand_w, champ_w in singles:
            np.testing.assert_allclose(cand_w, champ_w)


if __name__ == "__main__":
    unittest.main()
