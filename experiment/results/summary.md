# gs_sac_a03_gold: run summary

Track: a03_centerline

345 episodes · 93k env steps · 1.2 h · finish rate (last 10%) 47% · PB 26.21 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-34 | 9,074 | +2974.9 | 83% | 15% | 35.13 s |
| 35-69 | 18,421 | +3038.2 | 83% | 11% | 28.37 s |
| 70-103 | 26,429 | +2880.1 | 80% | 9% | 33.30 s |
| 104-138 | 35,296 | +3061.7 | 87% | 17% | 30.66 s |
| 139-172 | 45,864 | +4126.3 | 100% | 53% | 28.40 s |
| 173-207 | 56,478 | +3493.3 | 100% | 43% | 29.83 s |
| 208-241 | 65,919 | +3510.7 | 100% | 47% | 27.85 s |
| 242-276 | 75,408 | +3327.3 | 95% | 46% | 26.21 s |
| 277-310 | 83,846 | +4313.8 | 103% | 56% | 26.76 s |
| 311-345 | 93,023 | +3439.1 | 96% | 46% | 26.73 s |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 7 | 38.51 s |
| 13 | 35.13 s |
| 35 | 28.37 s |
| 225 | 27.85 s |
| 266 | 26.21 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 276 | +5809.4 | 140% | 26.86 s | timeout |
| 287 | +5666.6 | 135% | 28.05 s | timeout |
| 329 | +5475.9 | 130% | 28.75 s | timeout |
| 279 | +5468.1 | 130% | 30.07 s | timeout |
| 338 | +5457.9 | 130% | 28.76 s | timeout |
| 260 | +5455.0 | 130% | 30.00 s | timeout |
| 169 | +5423.5 | 129% | 28.78 s | timeout |
| 274 | +5415.7 | 130% | 30.20 s | timeout |
| 327 | +5414.6 | 126% | 26.73 s | timeout |
| 318 | +5391.0 | 127% | 29.99 s | timeout |

## Plots

- [Summary dashboard](long_run_dashboard.png)
- [Learning curves](learning_curves.png)
- [Track progress over training](progress_heatmap.png)
- [Termination reasons over training](termination_share.png)
- [Finish rate and finish times](finish_progression.png)
- [Trajectories by training time](trajectory_overlay.png)
- [Speed on track, early vs late](speed_map.png)
- [Reward components over training](reward_components_trend.png)
- [Accel / brake share over training](action_mix_trend.png)

Finish times are in race seconds (best lap of the episode).
