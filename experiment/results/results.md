# Experiment: gs_sac_long_horizon_headless

**Track:** a03_centerline

## Timings

- **Start:** 2027-01-01 17:10:29
- **End:** 2027-01-01 17:53:00
- **Total runtime:** 42m 31.0s

| Phase | Duration |
|-------|----------|
| Greedy | 42m 28.3s |

## Run Parameters

### Code Version

`0.10.12`

### Training

| Parameter | Value |
|-----------|-------|
| track | a03_centerline |
| speed | 5.0 |
| in_game_episode_s | 60.0 |
| n_sims | 1 |
| patience | 0 |
| n_lidar_rays | 0 |
| policy_type | sac |
| action_window_ticks | 5 |
| decision_offset_pct | 0.75 |
| policy_params | {'total_timesteps': 3000000, 'buffer_size': 750000, 'batch_size': 256, 'learning_starts': 5000, 'train_freq': 1, 'tau': 0.005, 'gamma': 0.99, 'checkpoint_freq': 15000} |

### Reward Config

| Parameter | Value |
|-----------|-------|
| progress_weight | 2000.0 |
| centerline_weight | -0.001 |
| centerline_exp | 2.0 |
| speed_weight | 0.0084 |
| step_penalty | -0.01 |
| finish_bonus | 1000.0 |
| finish_time_weight | -10.0 |
| par_time_s | 30.0 |
| accel_bonus | 0.1 |
| airborne_penalty | -0.166 |
| lidar_wall_weight | 0.0 |
| crash_threshold_m | 25.0 |
| no_progress_patience_ticks | 600 |
| no_progress_min_ticks | 1000 |
| track_name | a03_centerline |
| centerline_path | games/tmnf/tracks/a03_centerline.npy |
| curiosity_type | none |
| curiosity_weight | 0.01 |
| curiosity_feature_dim | 8 |
| curiosity_hidden_size | 32 |
| curiosity_lr | 0.001 |
| curiosity_beta | 0.2 |
| curiosity_seed | 42 |

## Training overview

Text summary: [summary.md](summary.md)

![Summary dashboard](long_run_dashboard.png)

![Learning curves](learning_curves.png)

![Track progress over training](progress_heatmap.png)

![Termination reasons over training](termination_share.png)

![Finish rate and finish times](finish_progression.png)

![Trajectories by training time](trajectory_overlay.png)

![Speed on track, early vs late](speed_map.png)

![Reward components over training](reward_components_trend.png)

## Greedy Phase

Best reward: **+10304.0**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
| 2235 |    +74.8 | 0.034    | —           | 6.76m   | no_progress  |  |
| 2236 |    -83.7 | 0.000    | —           | 0.47m   | no_progress  |  |
| 2237 |  +7064.9 | 0.806    | 33.1s       | 3.63m   | timeout      |  |
| 2238 |    -87.9 | 0.000    | —           | 0.48m   | no_progress  |  |
| 2239 |  +7374.5 | 0.936    | 31.7s       | 4.37m   | timeout      |  |
| 2240 | +10304.0 | 0.426    | 23.1s       | 2.49m   | timeout      |  |
| 2241 |  +9009.7 | 0.061    | 24.5s       | 2.73m   | timeout      |  |
| 2242 |  +9491.8 | 0.196    | 23.9s       | 3.35m   | timeout      |  |
| 2243 |  +4494.1 | 0.026    | 26.2s       | 4.44m   | no_progress  |  |
| 2244 |  +4775.8 | 0.129    | 30.4s       | 4.99m   | timeout      |  |
| 2245 |    -57.8 | 0.000    | —           | 0.26m   | no_progress  |  |
| 2246 |  +5165.0 | 0.215    | 27.3s       | 2.97m   | no_progress  |  |
| 2247 |  +8849.1 | 0.035    | 27.1s       | 3.57m   | timeout      |  |
| 2248 |   +104.5 | 0.006    | —           | 3.46m   | no_progress  |  |
| 2249 |  +9906.5 | 0.311    | 24.7s       | 2.81m   | timeout      |  |
| 2250 |  +8758.1 | 0.028    | 27.5s       | 2.78m   | timeout      |  |
| 2251 |  +2667.0 | 0.833    | —           | 4.56m   | no_progress  |  |
| 2252 |   +657.6 | 0.206    | —           | 6.14m   | no_progress  |  |
| 2253 |  +5870.1 | 0.500    | 46.9s       | 3.56m   | timeout      |  |
| 2254 |  +4355.8 | 0.000    | 29.1s       | 3.06m   | no_progress  |  |
| 2255 |  +9530.7 | 0.210    | 25.1s       | 2.79m   | timeout      |  |
| 2256 |  +3041.7 | 0.910    | —           | 4.60m   | no_progress  |  |
| 2257 |  +5651.5 | 0.362    | 31.6s       | 3.40m   | timeout      |  |
| 2258 |  +4253.1 | 0.000    | 37.1s       | 3.38m   | no_progress  |  |
| 2259 |  +6616.8 | 0.685    | 41.7s       | 3.29m   | timeout      |  |
| 2260 |  +6296.6 | 0.608    | 41.9s       | 3.45m   | timeout      |  |
| 2261 |  +4340.9 | 0.000    | 27.1s       | 2.98m   | no_progress  |  |
| 2262 |  +5934.4 | 0.494    | 28.1s       | 3.75m   | timeout      |  |
| 2263 |  +9764.8 | 0.276    | 23.9s       | 2.42m   | timeout      |  |
| 2264 |  +8647.1 | 0.000    | 25.2s       | 2.67m   | timeout      |  |
| 2265 |  +8773.5 | 0.005    | 22.2s       | 2.58m   | timeout      |  |
| 2266 |  +9492.1 | 0.202    | 24.1s       | 2.31m   | timeout      |  |
| 2267 |  +9355.6 | 0.174    | 25.3s       | 3.03m   | timeout      |  |
| 2268 |  +9269.3 | 0.142    | 25.9s       | 2.64m   | timeout      |  |
| 2269 |  +9716.8 | 0.267    | 23.1s       | 2.21m   | timeout      |  |
| 2270 |  +8770.0 | 0.013    | 27.1s       | 2.71m   | timeout      |  |
| 2271 |  +9767.4 | 0.276    | 23.6s       | 2.82m   | timeout      |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 78.4% (29/37 sims) |
| Best track progress | 0.9365 |
| Mean track progress | 0.2533 |
| Best finish time | 22.2s |
| Mean finish time | 28.6s |
| Mean abs lateral offset | 3.187m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
