# gs_sac_a03_gold: run summary

Track: a03_centerline

474 episodes · 137k env steps · 1.8 h · finish rate (last 10%) 85% · PB 23.27 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-47 | 14,278 | +4644.9 | 111% | 66% | 25.07 s |
| 48-94 | 26,681 | +4305.8 | 102% | 55% | 24.43 s |
| 95-142 | 41,360 | +4931.0 | 115% | 69% | 23.84 s |
| 143-189 | 55,460 | +5163.6 | 122% | 72% | 23.92 s |
| 190-237 | 68,534 | +5043.9 | 120% | 77% | 23.37 s |
| 238-284 | 81,810 | +5036.6 | 121% | 70% | 24.78 s |
| 285-331 | 95,250 | +4880.1 | 117% | 62% | 23.98 s |
| 332-379 | 107,284 | +5384.7 | 127% | 71% | 23.57 s |
| 380-426 | 122,189 | +5781.8 | 139% | 85% | 23.27 s |
| 427-474 | 137,045 | +5691.5 | 136% | 83% | 23.77 s |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 3 | 27.17 s |
| 4 | 25.66 s |
| 36 | 25.07 s |
| 79 | 24.43 s |
| 99 | 23.84 s |
| 199 | 23.37 s |
| 406 | 23.30 s |
| 423 | 23.27 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 457 | +6606.8 | 160% | 23.85 s | timeout |
| 423 | +6576.5 | 158% | 23.27 s | timeout |
| 424 | +6509.5 | 157% | 24.01 s | timeout |
| 417 | +6486.1 | 158% | 25.43 s | timeout |
| 308 | +6458.9 | 156% | 24.25 s | timeout |
| 412 | +6454.4 | 155% | 24.59 s | timeout |
| 466 | +6453.8 | 156% | 25.07 s | timeout |
| 354 | +6439.5 | 154% | 23.57 s | timeout |
| 455 | +6421.1 | 155% | 24.86 s | timeout |
| 315 | +6405.1 | 155% | 23.98 s | timeout |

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

Trajectories were recorded for 241 of 474 episodes.
