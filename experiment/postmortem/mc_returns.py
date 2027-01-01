"""Actual discounted returns in the replay buffer against the network's Q for the action taken."""
import sys, json, numpy as np, yaml
D = sys.argv[1]
z = np.load(D + "resume/trainer_state.npz")
obs, act, rew, done = z["replay_obs"], z["replay_act"], z["replay_rew"], z["replay_done"].astype(bool)
gamma = 0.99
G = np.zeros(len(rew)); run = 0.0; valid = np.zeros(len(rew), bool); seen_done = False
for i in range(len(rew) - 1, -1, -1):
    if done[i]:
        run = 0.0; seen_done = True
    run = rew[i] + gamma * run
    G[i] = run; valid[i] = seen_done
c = yaml.safe_load(open(D + "resume/policy_weights.yaml"))
sc = np.array(json.load(open(D + "policy_weights_obs_scales.json"))["scales"], dtype=np.float32)
h = obs / sc
W = [np.array(w, dtype=np.float32) for w in c["online_weights"]]; B = [np.array(b, dtype=np.float32) for b in c["online_biases"]]
for i, (w, b) in enumerate(zip(W, B)):
    h = h @ w.T + b
    if i < len(W) - 1: h = np.maximum(0, h)
qa = h[np.arange(len(act)), act]
out = {
    "transitions_with_known_return": int(valid.sum()),
    "reward_per_step_mean": float(rew.mean()), "reward_max": float(rew.max()), "reward_min": float(rew.min()),
    "steps_with_reward_1": int((rew > 0.5).sum()), "episodes_in_buffer": int(done.sum()),
    "actual_return_mean": float(G[valid].mean()), "actual_return_p99": float(np.percentile(G[valid], 99)), "actual_return_max": float(G[valid].max()),
    "q_taken_mean": float(qa[valid].mean()), "q_taken_min": float(qa[valid].min()), "q_taken_max": float(qa[valid].max()),
    "corr_q_vs_return": float(np.corrcoef(qa[valid], G[valid])[0, 1]),
    "upper_bound_if_reward_1_every_step": 1 / (1 - gamma),
}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[2], "w"), indent=1)
