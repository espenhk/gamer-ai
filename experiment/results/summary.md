# gs_sac_long_horizon_headless: run summary

Track: a03_centerline

37 episodes · 46.4k env steps · 0.7 h · finish rate (last 10%) 100% · PB 22.23 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-3 | 1,365 | +74.8 | 3% | 33% | 33.07 s |
| 4-7 | 6,520 | +8192.1 | 200% | 75% | 23.12 s |
| 8-11 | 10,555 | +4635.0 | 108% | 75% | 23.94 s |
| 12-14 | 13,169 | +5165.0 | 121% | 67% | 27.07 s |
| 15-18 | 17,293 | +5712.6 | 143% | 50% | 24.73 s |
| 19-22 | 21,434 | +5113.0 | 125% | 75% | 25.10 s |
| 23-25 | 25,027 | +5651.5 | 136% | 100% | 31.60 s |
| 26-29 | 31,363 | +6115.5 | 155% | 100% | 23.87 s |
| 30-33 | 38,593 | +9064.6 | 209% | 100% | 22.23 s |
| 34-37 | 46,403 | +9493.0 | 220% | 100% | 23.08 s |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 3 | 33.07 s |
| 5 | 31.67 s |
| 6 | 23.12 s |
| 31 | 22.23 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 6 | +10304.0 | 243% | 23.12 s | timeout |
| 15 | +9906.5 | 231% | 24.73 s | timeout |
| 37 | +9767.4 | 228% | 23.60 s | timeout |
| 29 | +9764.8 | 228% | 23.87 s | timeout |
| 35 | +9716.8 | 227% | 23.08 s | timeout |
| 21 | +9530.7 | 221% | 25.10 s | timeout |
| 32 | +9492.1 | 220% | 24.10 s | timeout |
| 8 | +9491.8 | 220% | 23.94 s | timeout |
| 33 | +9355.6 | 217% | 25.27 s | timeout |
| 34 | +9269.3 | 214% | 25.87 s | timeout |

## Plots

- [Summary dashboard](long_run_dashboard.png)
- [Learning curves](learning_curves.png)
- [Track progress over training](progress_heatmap.png)
- [Termination reasons over training](termination_share.png)
- [Finish rate and finish times](finish_progression.png)
- [Trajectories by training time](trajectory_overlay.png)
- [Speed on track, early vs late](speed_map.png)
- [Reward components over training](reward_components_trend.png)

Finish times are in race seconds (best lap of the episode).
