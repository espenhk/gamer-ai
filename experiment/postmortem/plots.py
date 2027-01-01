import json, glob, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = sys.argv[1]
t = json.load(open(P + "/timeline.json"))
x = [(r["episodes"][0] + r["episodes"][1]) / 2 for r in t["rows"]]
score = [r["reward_components"].get("score", 0) for r in t["rows"]]
eps = [r["epsilon"] for r in t["rows"]]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x, score, color="#1f5fa8", marker="o", ms=3, label="game score per training episode (mean of 200)")
ax.axhline(0.6, color="#888", ls=":", lw=1); ax.text(5450, 0.68, "random play ≈ 0.6", ha="right", fontsize=8, color="#555")
ax.axvline(1255, color="#b5651d", ls="--", lw=1); ax.text(1275, 3.05, "epsilon reaches 0.05", fontsize=8, color="#b5651d")
ax.axvline(1465, color="#777", ls="--", lw=1); ax.text(1485, 0.15, "buffer holds only\nepsilon-0.05 data", fontsize=8, color="#555")
ax.axvspan(1800, 2600, color="#d9534f", alpha=0.12); ax.text(2200, 2.55, "collapse", ha="center", fontsize=9, color="#a33")
ax.set_xlabel("training episode"); ax.set_ylabel("game score (unseeded, with exploration)"); ax.set_ylim(0, 3.3)
ax2 = ax.twinx(); ax2.plot(x, eps, color="#b5651d", lw=1, label="epsilon"); ax2.set_ylabel("epsilon", color="#b5651d"); ax2.set_ylim(0, 1.05)
ax.set_title("sc2-dqn-mtb: training score and exploration rate", fontsize=10)
ax.legend(loc="upper right", fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(P + "/timeline.png", dpi=150)

fig, ax = plt.subplots(figsize=(8, 4.2))
order = ["no_double", "as_run", "target5000", "four_fns", "lr1e-4", "four_fns_target5000_lr1e-4", "target5000_lr1e-4", "gamma0.9", "gamma0.95_target2000_lr1e-4", "gamma0.9_target2000_lr1e-4"]
for lab in order:
    d = json.load(open(f"{P}/offline_{lab}.json")); h = d["history"]
    ax.plot([r["step"] / 1000 for r in h[1:]], [max(r["q_mean"], 1e-2) for r in h[1:]], lw=2.2 if lab == "as_run" else 1.1, label=lab.replace("_", " "), color="black" if lab == "as_run" else None)
ax.axhline(0.144, color="#2a7", ls="--", lw=1.2); ax.text(198, 0.16, "mean return actually in the data: 0.14", ha="right", fontsize=8, color="#2a7")
ax.axhline(100, color="#999", ls=":", lw=1); ax.text(198, 112, "bound if every step paid 1: 100", ha="right", fontsize=8, color="#666")
ax.set_yscale("log"); ax.set_xlabel("gradient steps on the fixed replay buffer (thousands)"); ax.set_ylabel("mean Q over available actions")
ax.set_title("Fresh networks trained offline on the run's 50,000 saved transitions", fontsize=10)
ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93)); fig.tight_layout(); fig.savefig(P + "/offline_q_growth.png", dpi=150)
