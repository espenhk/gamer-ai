"""Deterministic checks of sc2_neural_dqn's update rule on problems with a known answer (no game)."""
import json, sys, numpy as np
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2NeuralDQNPolicy
from games.sc2.actions import DISCRETE_ACTIONS as DA
spec = get_spec("MoveToBeacon", "minigame")
kw = dict(hidden_sizes=[32, 32], target_update_freq=200, learning_rate=0.001, gamma=0.99, race="terran", seed=0)
N = len(DA); rng = np.random.default_rng(0)
avail = np.zeros(N, bool); avail[np.isin(DA[:, 0].astype(int), [0, 1, 2, 3, 6, 11, 12, 13, 14, 15])] = True   # the 388 rows MoveToBeacon offers
rows = np.where(avail)[0]
obs0 = np.array([0, 0, 1, 0, 1, 1, 45, 4, 80, 30, 25, 32, 23, 33, 35], dtype=np.float32)
out = {}
# 1. No bootstrapping: every transition is terminal, reward depends on the action. Q(a) must equal the reward.
pol = SC2NeuralDQNPolicy(spec, **kw)
r_of = np.zeros(N, np.float32); r_of[rows] = rng.uniform(-1, 1, len(rows)).astype(np.float32)
for s in range(30000):
    a = rng.choice(rows, 64)
    o = np.repeat(obs0[None], 64, 0)
    pol._gradient_step(o, a, r_of[a], o, np.ones(64, np.float32), np.repeat(avail[None], 64, 0))
q = pol._q_values(pol._online, obs0 / pol._scales)
out["terminal_only_max_abs_error"] = float(np.abs(q[rows] - r_of[rows]).max())
# 2. Bootstrapping with a known fixed point: one state, never terminal, every action pays 0.01. Q* = 0.01 / (1 - 0.99) = 1.0.
pol = SC2NeuralDQNPolicy(spec, **kw)
hist = []
for s in range(200001):
    if s % 20000 == 0:
        q = pol._q_values(pol._online, obs0 / pol._scales)[rows]; hist.append([s, float(q.mean()), float(q.max()), float(q.min())])
    a = rng.choice(rows, 64); o = np.repeat(obs0[None], 64, 0)
    pol._gradient_step(o, a, np.full(64, 0.01, np.float32), o, np.zeros(64, np.float32), np.repeat(avail[None], 64, 0))
out["one_state_constant_reward"] = dict(true_q=1.0, history_step_mean_max_min=hist)
# 3. Same, but the buffer only ever holds ONE of the 388 actions (what a 95%-greedy policy produces): the other 387 Q-values are never trained.
pol = SC2NeuralDQNPolicy(spec, **kw)
hist = []; a_only = rows[5]
for s in range(200001):
    if s % 20000 == 0:
        q = pol._q_values(pol._online, obs0 / pol._scales)[rows]; hist.append([s, float(q[5]), float(q.max()), float(np.delete(q, 5).mean())])
    a = np.full(64, a_only); o = np.repeat(obs0[None], 64, 0)
    pol._gradient_step(o, a, np.full(64, 0.01, np.float32), o, np.zeros(64, np.float32), np.repeat(avail[None], 64, 0))
out["one_state_one_action_in_buffer"] = dict(true_q=1.0, history_step_qtaken_qmax_qothersmean=hist)
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
