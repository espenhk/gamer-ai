# gs_sac_long_horizon_headless: run summary

Track: a03_centerline

64 episodes · 110k env steps · 1.8 h · finish rate (last 10%) 67% · PB 21.70 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-6 | 10,710 | +8896.2 | 207% | 100% | 22.98 s |
| 7-12 | 23,949 | +9814.0 | 229% | 100% | 22.23 s |
| 13-19 | 39,193 | +10254.7 | 241% | 100% | 21.84 s |
| 20-25 | 52,881 | +10159.0 | 238% | 100% | 22.43 s |
| 26-32 | 65,294 | +9867.0 | 232% | 71% | 22.08 s |
| 33-38 | 78,510 | +10006.6 | 234% | 100% | 22.28 s |
| 39-44 | 87,956 | +9069.9 | 210% | 100% | 23.14 s |
| 45-51 | 96,964 | +9178.2 | 211% | 71% | 22.93 s |
| 52-57 | 102,415 | +5159.5 | 124% | 67% | 24.18 s |
| 58-64 | 110,441 | +4392.4 | 103% | 71% | 21.70 s |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 1 | 23.38 s |
| 4 | 22.98 s |
| 11 | 22.23 s |
| 13 | 21.86 s |
| 15 | 21.84 s |
| 64 | 21.70 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 12 | +10712.9 | 254% | 22.72 s | timeout |
| 26 | +10696.3 | 254% | 22.26 s | timeout |
| 34 | +10647.6 | 252% | 22.62 s | timeout |
| 22 | +10562.6 | 250% | 22.84 s | timeout |
| 35 | +10519.2 | 249% | 22.81 s | timeout |
| 15 | +10512.0 | 248% | 21.84 s | timeout |
| 17 | +10459.2 | 247% | 22.26 s | timeout |
| 13 | +10450.1 | 246% | 21.86 s | timeout |
| 29 | +10443.5 | 246% | 23.13 s | timeout |
| 30 | +10304.3 | 242% | 22.08 s | timeout |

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
