# Experiment: gs_sac_long_horizon_headless

**Track:** a03_centerline

## Timings

- **Start:** 2027-01-01 15:19:05
- **End:** 2027-01-01 17:07:28
- **Total runtime:** 1h 48m 23.4s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 48m 20.5s |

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

Best reward: **+10712.9**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
| 2171 | +10099.0 | 0.366    | 23.4s       | 2.51m   | timeout      |  |
| 2172 |  +9123.8 | 0.093    | 25.6s       | 3.12m   | timeout      |  |
| 2173 |  +8668.7 | 0.043    | 23.5s       | 3.71m   | timeout      |  |
| 2174 |  +9706.9 | 0.252    | 23.0s       | 2.12m   | timeout      |  |
| 2175 |  +7597.6 | 0.978    | 25.0s       | 3.70m   | timeout      |  |
| 2176 |  +7179.0 | 0.823    | 32.2s       | 3.57m   | timeout      |  |
| 2177 | +10237.1 | 0.399    | 23.8s       | 2.01m   | timeout      |  |
| 2178 |  +9391.0 | 0.173    | 24.9s       | 2.64m   | timeout      |  |
| 2179 |  +7543.2 | 0.936    | 29.1s       | 2.63m   | timeout      |  |
| 2180 |  +9246.9 | 0.139    | 24.7s       | 2.42m   | timeout      |  |
| 2181 | +10268.0 | 0.412    | 22.2s       | 1.80m   | timeout      |  |
| 2182 | +10712.9 | 0.536    | 22.7s       | 2.04m   | timeout      |  |
| 2183 | +10450.1 | 0.464    | 21.9s       | 2.18m   | timeout      |  |
| 2184 |  +9746.5 | 0.267    | 24.2s       | 1.82m   | timeout      |  |
| 2185 | +10512.0 | 0.484    | 21.8s       | 2.12m   | timeout      |  |
| 2186 | +10254.7 | 0.410    | 23.2s       | 2.30m   | timeout      |  |
| 2187 | +10459.2 | 0.468    | 22.3s       | 2.42m   | timeout      |  |
| 2188 |  +9890.0 | 0.311    | 24.6s       | 2.15m   | timeout      |  |
| 2189 |  +4383.6 | 0.000    | 24.1s       | 2.28m   | no_progress  |  |
| 2190 | +10083.1 | 0.364    | 22.4s       | 2.76m   | timeout      |  |
| 2191 |  +9307.0 | 0.147    | 25.9s       | 2.20m   | timeout      |  |
| 2192 | +10562.6 | 0.503    | 22.8s       | 1.98m   | timeout      |  |
| 2193 | +10234.9 | 0.399    | 23.2s       | 2.05m   | timeout      |  |
| 2194 | +10300.5 | 0.421    | 23.4s       | 2.47m   | timeout      |  |
| 2195 |  +9932.4 | 0.315    | 23.2s       | 2.40m   | timeout      |  |
| 2196 | +10696.3 | 0.541    | 22.3s       | 2.22m   | timeout      |  |
| 2197 |  +9043.1 | 0.071    | 26.9s       | 1.96m   | timeout      |  |
| 2198 |  +9867.0 | 0.316    | 23.3s       | 2.69m   | timeout      |  |
| 2199 | +10443.5 | 0.455    | 23.1s       | 1.81m   | timeout      |  |
| 2200 | +10304.3 | 0.423    | 22.1s       | 2.44m   | timeout      |  |
| 2201 |  +1394.1 | 0.434    | —           | 4.59m   | no_progress  |  |
| 2202 |    -88.7 | 0.000    | —           | 1.42m   | no_progress  |  |
| 2203 |  +9719.0 | 0.252    | 24.0s       | 2.22m   | timeout      |  |
| 2204 | +10647.6 | 0.523    | 22.6s       | 2.28m   | timeout      |  |
| 2205 | +10519.2 | 0.489    | 22.8s       | 2.34m   | timeout      |  |
| 2206 | +10294.1 | 0.423    | 22.3s       | 2.11m   | timeout      |  |
| 2207 |  +9016.0 | 0.073    | 25.0s       | 2.81m   | timeout      |  |
| 2208 |  +9712.8 | 0.251    | 22.5s       | 2.59m   | timeout      |  |
| 2209 |  +4400.3 | 0.000    | 25.1s       | 2.20m   | no_progress  |  |
| 2210 |  +9093.7 | 0.092    | 25.9s       | 3.37m   | timeout      |  |
| 2211 |  +9080.5 | 0.103    | 23.1s       | 2.91m   | timeout      |  |
| 2212 |  +9705.2 | 0.247    | 23.4s       | 2.72m   | timeout      |  |
| 2213 |  +9059.4 | 0.132    | 26.2s       | 4.07m   | timeout      |  |
| 2214 |  +7124.6 | 0.901    | 24.5s       | 5.71m   | timeout      |  |
| 2215 |  +4332.9 | 0.000    | 26.7s       | 2.14m   | no_progress  |  |
| 2216 |  +9550.5 | 0.203    | 25.1s       | 2.07m   | timeout      |  |
| 2217 | +10290.1 | 0.425    | 22.9s       | 2.53m   | timeout      |  |
| 2218 |    -87.7 | 0.000    | —           | 0.74m   | no_progress  |  |
| 2219 |   +883.2 | 0.315    | —           | 8.59m   | timeout      |  |
| 2220 |  +9178.2 | 0.108    | 23.4s       | 3.21m   | timeout      |  |
| 2221 |  +9495.0 | 0.199    | 24.4s       | 2.33m   | timeout      |  |
| 2222 |  +5971.5 | 0.480    | 24.2s       | 3.29m   | no_progress  |  |
| 2223 |    -26.3 | 0.000    | —           | 0.26m   | no_progress  |  |
| 2224 |  +2932.6 | 0.870    | —           | 2.08m   | crash        |  |
| 2225 |  +9139.0 | 0.089    | 25.6s       | 3.49m   | timeout      |  |
| 2226 |  +8683.3 | 0.000    | 28.4s       | 2.54m   | timeout      |  |
| 2227 |  +4347.5 | 0.009    | 26.9s       | 4.00m   | no_progress  |  |
| 2228 |  +4249.2 | 0.000    | 32.7s       | 4.01m   | no_progress  |  |
| 2229 |  +4392.4 | 0.032    | 32.4s       | 3.56m   | no_progress  |  |
| 2230 |  +2454.2 | 0.857    | —           | 8.46m   | timeout      |  |
| 2231 |    -87.0 | 0.000    | —           | 0.14m   | no_progress  |  |
| 2232 |  +8921.1 | 0.047    | 25.5s       | 3.08m   | timeout      |  |
| 2233 |  +9998.6 | 0.350    | 22.8s       | 2.56m   | timeout      |  |
| 2234 | +10010.8 | 0.340    | 21.7s       | 2.86m   | timeout      |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 87.5% (56/64 sims) |
| Best track progress | 0.9782 |
| Mean track progress | 0.3086 |
| Best finish time | 21.7s |
| Mean finish time | 24.5s |
| Mean abs lateral offset | 2.747m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
