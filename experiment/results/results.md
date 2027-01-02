# Experiment: gs_sac_a02_transfer

**Track:** a02_centerline

## Timings

- **Start:** 2027-01-02 13:14:23
- **End:** 2027-01-02 13:18:14
- **Total runtime:** 3m 51.1s

| Phase | Duration |
|-------|----------|
| Greedy | 3m 48.7s |

## Run Parameters

### Code Version

`0.10.12`

### Training

| Parameter | Value |
|-----------|-------|
| track | a02_centerline |
| speed | 5.0 |
| in_game_episode_s | 40.0 |
| n_sims | 1 |
| patience | 0 |
| n_lidar_rays | 0 |
| policy_type | sac |
| action_window_ticks | 5 |
| decision_offset_pct | 0.75 |
| policy_params | {'total_timesteps': 1500000, 'warm_start_from': 'experiments/tmnf/sac/a03_centerline/tmnf-sac-a03-source', 'warm_start_model': 'final', 'buffer_size': 750000, 'batch_size': 256, 'learning_starts': 5000, 'train_freq': 1, 'tau': 0.005, 'gamma': 0.99, 'checkpoint_freq': 15000} |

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
| track_name | a02_centerline |
| centerline_path | games/tmnf/tracks/a02_centerline.npy |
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

![Trajectories by training time](trajectory_overlay.png)

![Speed on track, early vs late](speed_map.png)

![Reward components over training](reward_components_trend.png)

![Accel / brake share over training](action_mix_trend.png)

## Greedy Phase

Best reward: **+766.5**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
|    0 |    +26.7 | 0.000    | —           | 1.09m   | no_progress  | **NEW BEST** |
|    1 |    +23.1 | 0.000    | —           | 1.46m   | no_progress  |  |
|    2 |    +22.4 | 0.000    | —           | 0.26m   | no_progress  |  |
|    3 |    +25.6 | 0.000    | —           | 1.25m   | no_progress  |  |
|    4 |    +17.1 | 0.000    | —           | 1.09m   | no_progress  |  |
|    5 |    +31.1 | 0.000    | —           | 1.90m   | no_progress  | **NEW BEST** |
|    6 |    +23.2 | 0.000    | —           | 1.17m   | no_progress  |  |
|    7 |    +25.7 | 0.000    | —           | 0.15m   | no_progress  |  |
|    8 |    +32.3 | 0.000    | —           | 1.13m   | no_progress  | **NEW BEST** |
|    9 |    +26.0 | 0.000    | —           | 0.21m   | no_progress  |  |
|   10 |   +206.7 | 0.079    | —           | 5.85m   | no_progress  | **NEW BEST** |
|   11 |   +316.7 | 0.085    | —           | 4.19m   | no_progress  | **NEW BEST** |
|   12 |    +17.6 | 0.007    | —           | 1.03m   | no_progress  |  |
|   13 |    +44.7 | 0.000    | —           | 0.39m   | no_progress  |  |
|   14 |    +36.2 | 0.000    | —           | 3.63m   | no_progress  |  |
|   15 |   +706.7 | 0.283    | —           | 7.17m   | no_progress  | **NEW BEST** |
|   16 |    +40.9 | 0.000    | —           | 1.09m   | no_progress  |  |
|   17 |    -23.4 | 0.000    | —           | 4.71m   | no_progress  |  |
|   18 |    +27.7 | 0.000    | —           | 1.86m   | no_progress  |  |
|   19 |   +430.2 | 0.140    | —           | 3.75m   | no_progress  |  |
|   20 |     -6.8 | 0.000    | —           | 3.99m   | no_progress  |  |
|   21 |     +6.3 | 0.000    | —           | 0.62m   | no_progress  |  |
|   22 |   +253.3 | 0.067    | —           | 5.29m   | no_progress  |  |
|   23 |    +30.1 | 0.000    | —           | 1.59m   | no_progress  |  |
|   24 |    +36.8 | 0.000    | —           | 6.02m   | no_progress  |  |
|   25 |   +766.5 | 0.271    | —           | 4.15m   | timeout      | **NEW BEST** |
|   26 |    +14.2 | 0.000    | —           | 0.22m   | no_progress  |  |
|   27 |    -21.9 | 0.000    | —           | 0.63m   | no_progress  |  |
|   28 |    +28.5 | 0.000    | —           | 1.31m   | no_progress  |  |
|   29 |    +28.0 | 0.000    | —           | 1.44m   | no_progress  |  |
|   30 |    -26.7 | 0.021    | —           | 6.65m   | no_progress  |  |
|   31 |    +27.4 | 0.000    | —           | 0.43m   | no_progress  |  |
|   32 |    +13.2 | 0.000    | —           | 0.65m   | no_progress  |  |
|   33 |    +29.7 | 0.000    | —           | 0.30m   | no_progress  |  |
|   34 |     -0.9 | 0.000    | —           | 2.67m   | no_progress  |  |
|   35 |    -49.7 | 0.000    | —           | 5.88m   | no_progress  |  |
|   36 |    +10.9 | 0.000    | —           | 1.19m   | no_progress  |  |
|   37 |    +16.4 | 0.000    | —           | 0.88m   | no_progress  |  |
|   38 |    +35.9 | 0.000    | —           | 1.74m   | no_progress  |  |
|   39 |    +47.0 | 0.000    | —           | 1.50m   | no_progress  |  |
|   40 |    -17.7 | 0.000    | —           | 3.59m   | no_progress  |  |
|   41 |    +54.6 | 0.000    | —           | 0.96m   | no_progress  |  |
|   42 |    +27.8 | 0.000    | —           | 1.24m   | no_progress  |  |
|   43 |     -5.2 | 0.021    | —           | 6.10m   | no_progress  |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 0.0% (0/44 sims) |
| Best track progress | 0.2834 |
| Mean track progress | 0.0221 |
| Mean abs lateral offset | 2.328m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
