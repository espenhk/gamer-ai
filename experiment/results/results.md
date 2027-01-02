# Experiment: gs_sac_a02_transfer

**Track:** a02_centerline

## Timings

- **Start:** 2027-01-02 13:19:39
- **End:** 2027-01-02 13:25:00
- **Total runtime:** 5m 20.9s

| Phase | Duration |
|-------|----------|
| Greedy | 5m 18.6s |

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

Best reward: **+1430.1**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
|   44 |    +15.5 | 0.000    | —           | 3.04m   | no_progress  |  |
|   45 |     -3.4 | 0.000    | —           | 3.08m   | no_progress  |  |
|   46 |    +41.5 | 0.000    | —           | 0.66m   | no_progress  |  |
|   47 |    -50.4 | 0.000    | —           | 7.80m   | no_progress  |  |
|   48 |    +43.0 | 0.000    | —           | 4.94m   | no_progress  |  |
|   49 |    +34.9 | 0.000    | —           | 1.79m   | no_progress  |  |
|   50 |    +31.7 | 0.000    | —           | 2.72m   | no_progress  |  |
|   51 |    +12.1 | 0.000    | —           | 3.47m   | no_progress  |  |
|   52 |    -11.8 | 0.000    | —           | 5.16m   | no_progress  |  |
|   53 |   +684.1 | 0.228    | —           | 6.18m   | no_progress  |  |
|   54 |    +31.9 | 0.000    | —           | 5.27m   | no_progress  |  |
|   55 |    +26.2 | 0.000    | —           | 2.38m   | no_progress  |  |
|   56 |   +263.2 | 0.087    | —           | 6.36m   | no_progress  |  |
|   57 |     +6.1 | 0.000    | —           | 5.48m   | no_progress  |  |
|   58 |   -166.6 | 0.000    | —           | 11.23m  | no_progress  |  |
|   59 |     +0.6 | 0.000    | —           | 5.43m   | no_progress  |  |
|   60 |    +17.5 | 0.000    | —           | 1.94m   | no_progress  |  |
|   61 |    +16.7 | 0.000    | —           | 6.87m   | no_progress  |  |
|   62 |     -2.5 | 0.000    | —           | 0.19m   | no_progress  |  |
|   63 |    +30.6 | 0.000    | —           | 1.23m   | no_progress  |  |
|   64 |    +23.5 | 0.000    | —           | 1.18m   | no_progress  |  |
|   65 |    +58.6 | 0.034    | —           | 4.87m   | no_progress  |  |
|   66 |     -1.2 | 0.000    | —           | 2.08m   | no_progress  |  |
|   67 |    +35.6 | 0.000    | —           | 0.73m   | no_progress  |  |
|   68 |    +46.2 | 0.000    | —           | 1.11m   | no_progress  |  |
|   69 |    +33.3 | 0.027    | —           | 6.95m   | no_progress  |  |
|   70 |    +19.5 | 0.000    | —           | 1.38m   | no_progress  |  |
|   71 |  +1430.1 | 0.499    | —           | 4.68m   | timeout      | **NEW BEST** |
|   72 |   +268.9 | 0.129    | —           | 8.41m   | no_progress  |  |
|   73 |     +6.4 | 0.000    | —           | 0.87m   | no_progress  |  |
|   74 |    +74.5 | 0.039    | —           | 6.19m   | no_progress  |  |
|   75 |    +11.1 | 0.000    | —           | 0.12m   | no_progress  |  |
|   76 |    -24.4 | 0.000    | —           | 7.26m   | no_progress  |  |
|   77 |     +4.9 | 0.000    | —           | 0.49m   | no_progress  |  |
|   78 |  +1007.4 | 0.375    | —           | 5.38m   | no_progress  |  |
|   79 |    +76.7 | 0.037    | —           | 6.86m   | no_progress  |  |
|   80 |   +715.6 | 0.226    | —           | 6.02m   | timeout      |  |
|   81 |    +70.9 | 0.032    | —           | 8.09m   | no_progress  |  |
|   82 |   +189.8 | 0.071    | —           | 6.50m   | no_progress  |  |
|   83 |   +203.5 | 0.062    | —           | 5.04m   | no_progress  |  |
|   84 |   +660.5 | 0.248    | —           | 4.08m   | no_progress  |  |
|   85 |   +992.6 | 0.359    | —           | 5.31m   | no_progress  |  |
|   86 |    +89.9 | 0.039    | —           | 5.92m   | no_progress  |  |
|   87 |   +275.2 | 0.139    | —           | 8.07m   | no_progress  |  |
|   88 |   +430.3 | 0.192    | —           | 8.36m   | no_progress  |  |
|   89 |   +153.9 | 0.062    | —           | 7.07m   | no_progress  |  |
|   90 |   +253.6 | 0.104    | —           | 6.43m   | no_progress  |  |
|   91 |   +989.7 | 0.398    | —           | 6.85m   | timeout      |  |
|   92 |   +197.8 | 0.058    | —           | 4.68m   | no_progress  |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 0.0% (0/49 sims) |
| Best track progress | 0.4988 |
| Mean track progress | 0.0703 |
| Mean abs lateral offset | 4.617m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
