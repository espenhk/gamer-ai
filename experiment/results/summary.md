# gs_sac_long_horizon_headless: run summary

Track: a03_centerline

401 episodes · 115k env steps · 1.7 h · finish rate (last 10%) 0% · best progress 88%

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-40 | 10,767 | +2692.5 | 76% | 0% | - |
| 41-80 | 22,597 | +2592.9 | 72% | 0% | - |
| 81-120 | 33,674 | +2416.6 | 67% | 0% | - |
| 121-160 | 44,057 | +2650.5 | 74% | 0% | - |
| 161-200 | 56,557 | +2513.5 | 70% | 0% | - |
| 201-240 | 68,455 | +2572.9 | 72% | 0% | - |
| 241-280 | 79,709 | +2656.8 | 75% | 0% | - |
| 281-320 | 91,950 | +2833.5 | 80% | 0% | - |
| 321-360 | 103,320 | +2826.4 | 80% | 0% | - |
| 361-401 | 115,492 | +2937.9 | 85% | 0% | - |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 331 | +3041.5 | 86% | - | timeout |
| 242 | +3035.1 | 86% | - | timeout |
| 367 | +3033.2 | 86% | - | timeout |
| 280 | +3031.3 | 85% | - | timeout |
| 125 | +3030.9 | 88% | - | timeout |
| 233 | +3029.1 | 86% | - | timeout |
| 65 | +3020.6 | 86% | - | timeout |
| 215 | +3018.3 | 86% | - | timeout |
| 57 | +3018.0 | 86% | - | timeout |
| 177 | +3017.4 | 86% | - | timeout |

## Plots

- [Summary dashboard](long_run_dashboard.png)
- [Learning curves](learning_curves.png)
- [Track progress over training](progress_heatmap.png)
- [Termination reasons over training](termination_share.png)
- [Trajectories by training time](trajectory_overlay.png)
- [Speed on track, early vs late](speed_map.png)
- [Reward components over training](reward_components_trend.png)
- [Accel / brake share over training](action_mix_trend.png)

Trajectories were recorded for 201 of 401 episodes.
