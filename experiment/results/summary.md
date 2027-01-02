# gs_sac_a02_transfer: run summary

Track: a02_centerline

44 episodes · 7.98k env steps · 0.1 h · finish rate (last 10%) 0% · best progress 28%

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-4 | 2,121 | +24.3 | 0% | 0% | - |
| 5-8 | 4,260 | +24.4 | 0% | 0% | - |
| 9-13 | 5,411 | +32.3 | 1% | 0% | - |
| 14-17 | 5,807 | +42.8 | 0% | 0% | - |
| 18-22 | 6,220 | +6.3 | 0% | 0% | - |
| 23-26 | 6,779 | +145.0 | 3% | 0% | - |
| 27-30 | 7,009 | +21.1 | 0% | 0% | - |
| 31-35 | 7,341 | +13.2 | 0% | 0% | - |
| 36-39 | 7,576 | +13.6 | 0% | 0% | - |
| 40-44 | 7,975 | +27.8 | 0% | 0% | - |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 26 | +766.5 | 27% | - | timeout |
| 16 | +706.7 | 28% | - | no_progress |
| 20 | +430.2 | 14% | - | no_progress |
| 12 | +316.7 | 8% | - | no_progress |
| 23 | +253.3 | 7% | - | no_progress |
| 11 | +206.7 | 8% | - | no_progress |
| 42 | +54.6 | 0% | - | no_progress |
| 40 | +47.0 | 0% | - | no_progress |
| 14 | +44.7 | 0% | - | no_progress |
| 17 | +40.9 | 0% | - | no_progress |

## Plots

- [Summary dashboard](long_run_dashboard.png)
- [Learning curves](learning_curves.png)
- [Track progress over training](progress_heatmap.png)
- [Termination reasons over training](termination_share.png)
- [Trajectories by training time](trajectory_overlay.png)
- [Speed on track, early vs late](speed_map.png)
- [Reward components over training](reward_components_trend.png)
- [Accel / brake share over training](action_mix_trend.png)
