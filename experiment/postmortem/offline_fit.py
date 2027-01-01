"""Train a FRESH sc2_neural_dqn network on the stopped run's own replay buffer (no game).

Samples minibatches from the 50,000 saved transitions exactly as the policy's update() does and
calls the policy's own _gradient_step, then logs the mean Q over available actions on a fixed
probe of states. The data never changes, so any growth of Q beyond the returns in the data is
produced by the update rule and its settings, not by the environment.
usage: offline_fit.py <experiment dir> <out.json> <label> [key=value ...]
"""
import sys, json, time, numpy as np
from games.sc2.obs_spec import get_spec
from games.sc2.sc2_policies import SC2NeuralDQNPolicy
from games.sc2.actions import DISCRETE_ACTIONS as DA

D, out, label = sys.argv[1], sys.argv[2], sys.argv[3]
kw = dict(hidden_sizes=[32, 32], replay_buffer_size=1000, batch_size=64, min_replay_size=2000, target_update_freq=200,
          learning_rate=0.001, gamma=0.99, double_dqn=True, huber_loss=True, max_grad_norm=10.0, race="terran", seed=0)
steps = 60000; fn_keep = None; clip_mask = False
for a in sys.argv[4:]:
    k, v = a.split("=")
    if k == "steps": steps = int(v)
    elif k == "fn_keep": fn_keep = [int(x) for x in v.split(",")]
    else: kw[k] = json.loads(v)
z = np.load(D + "resume/trainer_state.npz")
obs, act, rew, nxt = z["replay_obs"], z["replay_act"], z["replay_rew"], z["replay_next"]
done, mask = z["replay_done"].astype(np.float32), z["replay_mask"].astype(bool)
if fn_keep is not None:  # restrict the action set: drop transitions of other functions, mask the others out
    rows_ok = np.isin(DA[:, 0].astype(int), fn_keep)
    keep = rows_ok[act]
    obs, act, rew, nxt, done, mask = obs[keep], act[keep], rew[keep], nxt[keep], done[keep], mask[keep] & rows_ok
pol = SC2NeuralDQNPolicy(get_spec("MoveToBeacon", "minigame"), **kw)
rng = np.random.default_rng(1)
probe = rng.choice(len(act), 2000, replace=False)
sc = pol._scales
hist = []
t0 = time.time()
for s in range(steps + 1):
    if s % 2000 == 0:
        q = pol._q_values(pol._online, obs[probe] / sc)
        qa = np.where(mask[probe], q, np.nan)
        best = np.nanmax(qa, 1)
        hist.append(dict(step=s, q_mean=float(np.nanmean(qa)), q_max_mean=float(best.mean()), q_max=float(np.nanmax(qa)),
                         q_std_within_state=float(np.nanmean(np.nanstd(qa, 1))), q_taken_mean=float(q[np.arange(len(probe)), act[probe]].mean())))
        print(label, hist[-1], round(time.time() - t0), flush=True)
    i = rng.choice(len(act), 64, replace=False)
    pol._gradient_step(obs[i].astype(np.float32), act[i], rew[i].astype(np.float32), nxt[i].astype(np.float32), done[i], mask[i])
json.dump(dict(label=label, settings={k: v for k, v in kw.items()}, fn_keep=fn_keep, transitions=int(len(act)), history=hist), open(out, "w"), indent=1)
