# Experiment: gs_sac_long_horizon_headless

**Track:** a03_centerline

## Timings

- **Start:** 2027-01-01 13:29:44
- **End:** 2027-01-01 15:15:27
- **Total runtime:** 1h 45m 42.5s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 45m 39.8s |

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

Best reward: **+10802.8**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
| 2097 |  +8853.7 | 0.041    | 24.3s       | 2.99m   | timeout      |  |
| 2098 |  +2726.5 | 0.912    | —           | 7.80m   | timeout      |  |
| 2099 |  +2958.4 | 0.929    | —           | 7.55m   | no_progress  |  |
| 2100 |  +4933.0 | 0.180    | 31.8s       | 4.53m   | no_progress  |  |
| 2101 |  +4833.7 | 0.209    | 43.7s       | 3.80m   | timeout      |  |
| 2102 |  +6786.4 | 0.758    | 39.1s       | 3.59m   | timeout      |  |
| 2103 |  +2599.6 | 0.963    | —           | 9.73m   | no_progress  |  |
| 2104 |  +9089.1 | 0.094    | 25.2s       | 2.72m   | timeout      |  |
| 2105 |  +6759.8 | 0.710    | 25.7s       | 4.49m   | timeout      |  |
| 2106 |  +7257.2 | 0.867    | 32.3s       | 3.03m   | timeout      |  |
| 2107 |  +1474.4 | 0.501    | —           | 4.77m   | timeout      |  |
| 2108 |  +9095.8 | 0.115    | 24.4s       | 2.70m   | timeout      |  |
| 2109 |    -17.4 | 0.010    | —           | 5.40m   | no_progress  |  |
| 2110 |  +7391.2 | 0.927    | 31.2s       | 3.86m   | timeout      |  |
| 2111 |  +9217.6 | 0.125    | 26.8s       | 3.21m   | timeout      |  |
| 2112 |  +7423.4 | 0.901    | 27.5s       | 3.82m   | timeout      |  |
| 2113 |  +8993.3 | 0.060    | 26.4s       | 2.69m   | timeout      |  |
| 2114 |  +9831.3 | 0.295    | 25.1s       | 2.67m   | timeout      |  |
| 2115 | +10802.8 | 0.571    | 22.3s       | 2.50m   | timeout      |  |
| 2116 | +10558.6 | 0.494    | 22.7s       | 2.43m   | timeout      |  |
| 2117 |  +7406.2 | 0.914    | 37.0s       | 2.80m   | timeout      |  |
| 2118 |  +2791.0 | 0.884    | —           | 7.03m   | timeout      |  |
| 2119 |  +9363.6 | 0.163    | 23.3s       | 2.62m   | timeout      |  |
| 2120 |  +7497.3 | 0.923    | 25.3s       | 3.59m   | timeout      |  |
| 2121 |  +8683.7 | 0.001    | 26.4s       | 2.83m   | timeout      |  |
| 2122 |  +9195.1 | 0.122    | 25.6s       | 2.60m   | timeout      |  |
| 2123 |  +8910.6 | 0.036    | 23.7s       | 2.65m   | timeout      |  |
| 2124 |  +7273.2 | 0.867    | 24.1s       | 3.22m   | crash        |  |
| 2125 |  +2978.5 | 0.897    | —           | 4.07m   | no_progress  |  |
| 2126 |  +8814.7 | 0.021    | 24.4s       | 2.90m   | timeout      |  |
| 2127 |  +2489.6 | 0.964    | —           | 9.90m   | timeout      |  |
| 2128 | +10040.1 | 0.353    | 24.1s       | 3.01m   | timeout      |  |
| 2129 |     -4.9 | 0.009    | —           | 8.86m   | no_progress  |  |
| 2130 |  +8817.2 | 0.033    | 28.3s       | 2.52m   | timeout      |  |
| 2131 |  +9444.1 | 0.193    | 25.4s       | 2.56m   | timeout      |  |
| 2132 |  +8708.8 | 0.009    | 28.1s       | 3.14m   | timeout      |  |
| 2133 |  +9351.2 | 0.155    | 25.2s       | 2.37m   | timeout      |  |
| 2134 |  +9548.6 | 0.228    | 22.1s       | 3.41m   | timeout      |  |
| 2135 |  +6844.7 | 0.879    | 23.6s       | 6.94m   | timeout      |  |
| 2136 |  +8815.9 | 0.000    | 21.9s       | 2.42m   | no_progress  |  |
| 2137 |  +2694.0 | 0.963    | —           | 8.37m   | no_progress  |  |
| 2138 |  +3233.7 | 0.962    | —           | 3.74m   | no_progress  |  |
| 2139 | +10066.6 | 0.349    | 21.8s       | 1.92m   | timeout      |  |
| 2140 |  +8888.0 | 0.048    | 25.8s       | 2.79m   | timeout      |  |
| 2141 |  +8786.8 | 0.016    | 24.3s       | 2.68m   | timeout      |  |
| 2142 |    -87.1 | 0.000    | —           | 1.50m   | no_progress  |  |
| 2143 |  +9497.0 | 0.210    | 22.5s       | 3.14m   | timeout      |  |
| 2144 |  +9663.8 | 0.248    | 22.6s       | 2.68m   | timeout      |  |
| 2145 | +10664.3 | 0.528    | 22.1s       | 2.55m   | timeout      |  |
| 2146 |  +9721.2 | 0.264    | 24.2s       | 2.32m   | timeout      |  |
| 2147 |  +9807.0 | 0.285    | 22.0s       | 2.46m   | timeout      |  |
| 2148 |  +9361.3 | 0.157    | 24.1s       | 2.44m   | timeout      |  |
| 2149 |  +9788.7 | 0.284    | 23.1s       | 2.45m   | timeout      |  |
| 2150 |  +9475.0 | 0.195    | 22.2s       | 3.00m   | timeout      |  |
| 2151 |  +7022.3 | 0.777    | 23.0s       | 2.67m   | crash        |  |
| 2152 |  +7375.8 | 0.938    | 21.6s       | 5.14m   | no_progress  |  |
| 2153 |  +9469.8 | 0.193    | 22.3s       | 2.79m   | timeout      |  |
| 2154 | +10163.1 | 0.384    | 21.8s       | 2.23m   | timeout      |  |
| 2155 |  +8736.6 | 0.001    | 23.8s       | 3.04m   | timeout      |  |
| 2156 |  +9826.6 | 0.295    | 21.8s       | 2.37m   | timeout      |  |
| 2157 | +10234.7 | 0.413    | 23.7s       | 2.77m   | timeout      |  |
| 2158 |  +1956.7 | 0.672    | —           | 8.12m   | timeout      |  |
| 2159 |  +9426.7 | 0.179    | 22.4s       | 2.44m   | timeout      |  |
| 2160 |  +8690.6 | 0.003    | 27.0s       | 3.29m   | timeout      |  |
| 2161 |  +9838.4 | 0.289    | 24.1s       | 2.50m   | timeout      |  |
| 2162 |  +5622.5 | 0.382    | 27.2s       | 5.50m   | timeout      |  |
| 2163 |  +7137.6 | 0.812    | 25.4s       | 3.25m   | timeout      |  |
| 2164 |  +4198.6 | 0.020    | 57.9s       | 3.09m   | timeout      |  |
| 2165 |  +7348.7 | 0.961    | 25.8s       | 5.28m   | timeout      |  |
| 2166 | +10272.0 | 0.444    | 23.2s       | 3.07m   | timeout      |  |
| 2167 |  +9481.1 | 0.188    | 22.3s       | 2.07m   | timeout      |  |
| 2168 |  +9382.0 | 0.165    | 24.6s       | 2.28m   | timeout      |  |
| 2169 |  +6993.3 | 0.780    | 41.0s       | 2.64m   | timeout      |  |
| 2170 | +10375.7 | 0.445    | 22.2s       | 2.32m   | timeout      |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 82.4% (61/74 sims) |
| Best track progress | 0.9639 |
| Mean track progress | 0.4076 |
| Best finish time | 21.6s |
| Mean finish time | 26.1s |
| Mean abs lateral offset | 3.684m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
