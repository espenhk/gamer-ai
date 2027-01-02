# gs_sac_long_horizon_headless: run summary

Track: a03_centerline

408 episodes · 126k env steps · 1.8 h · finish rate (last 10%) 0% · PB 22.44 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-40 | 11,766 | +2958.1 | 85% | 0% | - |
| 41-81 | 24,294 | +2951.4 | 85% | 2% | 38.52 s |
| 82-122 | 36,181 | +2945.5 | 83% | 0% | - |
| 123-163 | 49,889 | +2964.6 | 85% | 0% | - |
| 164-204 | 62,854 | +2956.3 | 85% | 0% | - |
| 205-244 | 76,093 | +2972.3 | 85% | 2% | 22.44 s |
| 245-285 | 88,548 | +2955.9 | 85% | 0% | - |
| 286-326 | 100,399 | +2950.2 | 85% | 0% | - |
| 327-367 | 113,419 | +2969.7 | 86% | 0% | - |
| 368-408 | 125,662 | +2964.6 | 85% | 0% | - |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 43 | 38.52 s |
| 240 | 22.44 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 240 | +6218.0 | 152% | 22.44 s | timeout |
| 43 | +4362.2 | 102% | 38.52 s | timeout |
| 129 | +3191.4 | 93% | - | no_progress |
| 153 | +3146.3 | 90% | - | no_progress |
| 404 | +3138.5 | 90% | - | timeout |
| 114 | +3095.4 | 88% | - | timeout |
| 269 | +3080.6 | 88% | - | timeout |
| 65 | +3054.9 | 87% | - | crash |
| 381 | +3049.9 | 89% | - | timeout |
| 255 | +3046.5 | 88% | - | timeout |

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

Trajectories were recorded for 205 of 408 episodes.
