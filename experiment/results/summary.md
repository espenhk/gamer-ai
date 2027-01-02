# gs_sac_a02_transfer: run summary

Track: a02_centerline

49 episodes · 4.96k env steps · 0.1 h · finish rate (last 10%) 0% · best progress 50%

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-4 | 231 | +6.1 | 0% | 0% | - |
| 5-9 | 584 | +31.7 | 0% | 0% | - |
| 10-14 | 1,240 | +31.9 | 0% | 0% | - |
| 15-19 | 1,592 | +0.6 | 0% | 0% | - |
| 20-24 | 1,974 | +30.6 | 0% | 0% | - |
| 25-29 | 2,525 | +46.2 | 3% | 0% | - |
| 30-34 | 2,833 | +6.4 | 0% | 0% | - |
| 35-39 | 3,576 | +189.8 | 7% | 0% | - |
| 40-44 | 4,180 | +275.2 | 14% | 0% | - |
| 45-49 | 4,963 | +253.6 | 10% | 0% | - |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 28 | +1430.1 | 50% | - | timeout |
| 35 | +1007.4 | 38% | - | no_progress |
| 42 | +992.6 | 36% | - | no_progress |
| 48 | +989.7 | 40% | - | timeout |
| 37 | +715.6 | 23% | - | timeout |
| 10 | +684.1 | 23% | - | no_progress |
| 41 | +660.5 | 25% | - | no_progress |
| 45 | +430.3 | 19% | - | no_progress |
| 44 | +275.2 | 14% | - | no_progress |
| 29 | +268.9 | 13% | - | no_progress |

## Plots

- [Summary dashboard](long_run_dashboard.png)
- [Learning curves](learning_curves.png)
- [Track progress over training](progress_heatmap.png)
- [Termination reasons over training](termination_share.png)
- [Trajectories by training time](trajectory_overlay.png)
- [Speed on track, early vs late](speed_map.png)
- [Reward components over training](reward_components_trend.png)
- [Accel / brake share over training](action_mix_trend.png)
