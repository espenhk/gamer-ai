"""Timeline of the stopped run from its per-chunk data and its log: training score, reward, epsilon."""
import sys, re, json, gzip, glob, collections, numpy as np
D, LOG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
from games.sc2.actions import FUNCTION_IDS
def name(i):
    n = FUNCTION_IDS[int(i)]; return n if isinstance(n, str) else n[0]
sims = []
for f in sorted(glob.glob(D + "chunks/*.gz")):
    sims += json.load(gzip.open(f))["greedy_sims"]
print("episodes with chunk data", len(sims), "first", sims[0]["sim"], "last", sims[-1]["sim"], "keys", list(sims[0]["reward_components"])[:8] if sims[0].get("reward_components") else None)
# native score per training episode, in log order (the log also holds ~80 episodes lost at 17:12)
log = open(LOG).read()
scores = [int(m.group(1)) for m in re.finditer(r"finished after \d+ game steps.*score: \[np\.int32\((\d+)\)\]", log)]
rows = []
B = 200
for lo in range(0, len(sims), B):
    blk = sims[lo:lo + B]
    ac = collections.Counter()
    for s in blk:
        for k, v in (s.get("game_extras") or {}).get("action_counts", {}).items(): ac[name(k)] += v
    tot = sum(ac.values()) or 1
    comp = collections.defaultdict(float)
    for s in blk:
        for k, v in (s.get("reward_components") or {}).items(): comp[k] += v / len(blk)
    ep_mid = (blk[0]["sim"] + blk[-1]["sim"]) / 2
    steps_mid = ep_mid * 239
    rows.append(dict(episodes=[blk[0]["sim"], blk[-1]["sim"]], shaped_reward_mean=float(np.mean([s["reward"] for s in blk])),
                     epsilon=max(0.05, 1 - 0.95 * steps_mid / 300000), reward_components={k: round(v, 3) for k, v in comp.items() if abs(v) > 1e-9},
                     top_action_share=max(ac.values()) / tot if ac else None))
json.dump(dict(block=B, rows=rows, log_scores_per_200=[float(np.mean(scores[i:i + B])) for i in range(0, len(scores), B)]), open(OUT, "w"), indent=1)
for r in rows: print(r["episodes"], round(r["shaped_reward_mean"], 2), round(r["epsilon"], 3), r["reward_components"], round(r["top_action_share"], 3))
