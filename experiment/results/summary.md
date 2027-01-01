# gs_sac_long_horizon_headless: run summary

Track: a03_centerline

74 episodes · 120k env steps · 1.8 h · finish rate (last 10%) 100% · PB 21.65 s

![Summary dashboard](long_run_dashboard.png)

## Progress by tenth of training

| Episodes | Env steps at end | Median reward | Median progress | Finish rate | Best finish |
|----------|------------------|---------------|-----------------|-------------|-------------|
| 1-7 | 7,825 | +4833.7 | 118% | 57% | 24.30 s |
| 8-14 | 17,176 | +7257.2 | 187% | 71% | 24.45 s |
| 15-22 | 31,044 | +9105.4 | 209% | 88% | 22.26 s |
| 23-29 | 41,162 | +8683.7 | 200% | 86% | 23.34 s |
| 30-37 | 52,731 | +8816.0 | 203% | 75% | 24.14 s |
| 38-44 | 64,646 | +8815.9 | 200% | 71% | 21.75 s |
| 45-51 | 76,678 | +9663.8 | 225% | 86% | 22.03 s |
| 52-59 | 92,899 | +9415.5 | 218% | 100% | 21.65 s |
| 60-66 | 104,905 | +9426.7 | 218% | 86% | 21.83 s |
| 67-74 | 119,691 | +8365.3 | 206% | 100% | 22.20 s |

## Latest personal bests

| Episode | Finish time |
|---------|-------------|
| 1 | 24.30 s |
| 19 | 22.26 s |
| 38 | 22.15 s |
| 40 | 21.93 s |
| 43 | 21.75 s |
| 56 | 21.65 s |

## Best episodes by reward

| Episode | Reward | Progress | Finish time | Reason |
|---------|--------|----------|-------------|--------|
| 19 | +10802.8 | 257% | 22.26 s | timeout |
| 49 | +10664.3 | 253% | 22.11 s | timeout |
| 20 | +10558.6 | 249% | 22.66 s | timeout |
| 74 | +10375.7 | 244% | 22.20 s | timeout |
| 70 | +10272.0 | 244% | 23.17 s | timeout |
| 61 | +10234.7 | 241% | 23.71 s | timeout |
| 58 | +10163.1 | 238% | 21.84 s | timeout |
| 43 | +10066.6 | 235% | 21.75 s | timeout |
| 32 | +10040.1 | 235% | 24.14 s | timeout |
| 65 | +9838.4 | 229% | 24.07 s | timeout |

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
