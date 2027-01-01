# Experiment: gs_car_racing_cmaes_v2

**Game:** CarRacing-v3

## Timings

- **Start:** 2027-01-01 11:34:44
- **End:** 2027-01-01 12:35:23
- **Total runtime:** 1h 00m 38.4s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 00m 37.3s |

## Run Parameters

### Code Version

`0.10.12+g906d90a`

### Training

| Parameter | Value |
|-----------|-------|
| track | car_racing |
| speed | 1.0 |
| n_sims | 1000 |
| in_game_episode_s | 20.0 |
| policy_type | cmaes |
| n_workers | 2 |
| common_episode_seeds | True |
| champion_confirm_episodes | 20 |
| policy_params | {'population_size': 32, 'eval_episodes': 8, 'initial_sigma': 0.1, 'bias_term': True, 'proportional_pedals': True, 'initial_accel_bias': 0.5, 'initial_brake_bias': -0.5} |

### Reward Config

| Parameter | Value |
|-----------|-------|
| native_reward_scale | 1.0 |
| step_penalty | -0.1 |
| finish_bonus | 100.0 |
| crash_threshold_m | 25.0 |
| off_track_patience_steps | 25 |

## Greedy Phase

Best reward: **+941.3**

| Sim  | Reward   | Steps  | Standard | Tiles   | Lap time | Reason       | Result       |
|------|----------|--------|----------|---------|----------|--------------|-------------|
|  923 |   +903.0 | 268902 | +925.4   | 227/227 | 14.9s    | finish       |  |
|  924 |   +902.5 | 274131 | +912.2   | 295/295 | 17.6s    | finish       |  |
|  925 |   +934.9 | 271309 | +919.4   | 275/275 | 16.1s    | finish       |  |
|  926 |   +932.4 | 258723 | +913.6   | 301/301 | 17.3s    | finish       | **NEW BEST** |
|  927 |   +931.5 | 263914 | +922.7   | 265/265 | 15.5s    | finish       | **NEW BEST** |
|  928 |   +896.4 | 274760 | +920.4   | 282/282 | 15.9s    | finish       |  |
|  929 |   +925.8 | 275665 | +919.0   | 277/277 | 16.2s    | finish       | **NEW BEST** |
|  930 |   +902.7 | 259029 | +839.4   | 310/330 | —        | timeout      | **NEW BEST** |
|  931 |   +926.3 | 267712 | +919.3   | 280/280 | 16.1s    | finish       | **NEW BEST** |
|  932 |   +907.2 | 257739 | +919.5   | 266/266 | 16.1s    | finish       | **NEW BEST** |
|  933 |   +938.4 | 258012 | +915.9   | 288/288 | 16.8s    | finish       | **NEW BEST** |
|  934 |   +922.3 | 241522 | +908.1   | 310/310 | 18.4s    | finish       | **NEW BEST** |
|  935 |   +933.8 | 263269 | +912.1   | 297/297 | 17.6s    | finish       |  |
|  936 |   +933.6 | 262902 | +918.7   | 273/273 | 16.3s    | finish       |  |
|  937 |   +926.3 | 263812 | +907.5   | 309/309 | 18.5s    | finish       | **NEW BEST** |
|  938 |   +927.8 | 273833 | +919.4   | 270/270 | 16.1s    | finish       | **NEW BEST** |
|  939 |   +934.0 | 224678 | +909.0   | 311/311 | 18.2s    | finish       |  |
|  940 |   +908.9 | 272381 | +856.9   | 333/348 | —        | timeout      | **NEW BEST** |
|  941 |   +941.3 | 255065 | +925.3   | 266/266 | 14.9s    | finish       |  |
|  942 |   +929.9 | 266096 | +917.6   | 286/286 | 16.5s    | finish       |  |
|  943 |   +926.9 | 274932 | +922.4   | 255/255 | 15.5s    | finish       |  |
|  944 |   +897.7 | 274068 | +910.6   | 301/301 | 17.9s    | finish       |  |
|  945 |   +921.0 | 236698 | +910.9   | 302/302 | 17.8s    | finish       |  |
|  946 |   +930.6 | 226147 | +904.8   | 318/318 | 19.0s    | finish       |  |
|  947 |   +932.9 | 266773 | +913.8   | 291/291 | 17.2s    | finish       |  |
|  948 |   +909.2 | 266080 | +909.6   | 251/251 | 18.1s    | finish       |  |
|  949 |   +905.7 | 270619 | +920.3   | 268/268 | 15.9s    | finish       | **NEW BEST** |
|  950 |   +920.2 | 269345 | +918.2   | 261/261 | 16.4s    | finish       | **NEW BEST** |
|  951 |   +909.7 | 263861 | +915.0   | 259/259 | 17.0s    | finish       | **NEW BEST** |
|  952 |   +930.4 | 264124 | +921.6   | 277/277 | 15.7s    | finish       |  |
|  953 |   +939.2 | 261553 | +917.5   | 286/286 | 16.5s    | finish       |  |
|  954 |   +932.6 | 251995 | +901.8   | 305/305 | 19.6s    | finish       |  |
|  955 |   +926.9 | 255938 | +900.7   | 300/300 | 19.9s    | finish       | **NEW BEST** |
|  956 |   +930.6 | 268538 | +919.4   | 279/279 | 16.1s    | finish       | **NEW BEST** |
|  957 |   +926.7 | 268609 | +902.8   | 331/331 | 19.4s    | finish       |  |
|  958 |   +924.5 | 269837 | +915.1   | 298/298 | 17.0s    | finish       |  |
|  959 |   +929.9 | 253224 | +916.1   | 295/295 | 16.8s    | finish       |  |
|  960 |   +929.3 | 274772 | +905.5   | 330/330 | 18.9s    | finish       |  |
|  961 |   +932.9 | 249355 | +924.3   | 241/241 | 15.1s    | finish       |  |
|  962 |   +934.4 | 256831 | +923.9   | 272/272 | 15.2s    | finish       |  |
|  963 |   +929.3 | 225393 | +913.0   | 291/291 | 17.4s    | finish       |  |
|  964 |   +893.8 | 270862 | +851.1   | 331/348 | —        | timeout      | **NEW BEST** |
|  965 |   +935.8 | 266422 | +921.2   | 275/275 | 15.8s    | finish       |  |
|  966 |   +930.2 | 272473 | +926.8   | 269/269 | 14.6s    | finish       |  |
|  967 |   +925.6 | 256147 | +921.5   | 261/261 | 15.7s    | finish       |  |
|  968 |   +904.8 | 258276 | +915.7   | 279/279 | 16.9s    | finish       |  |
|  969 |   +936.9 | 260818 | +926.9   | 256/256 | 14.6s    | finish       | **NEW BEST** |
|  970 |   +901.7 | 266120 | +915.1   | 293/293 | 17.0s    | finish       | **NEW BEST** |
|  971 |   +908.5 | 279291 | +908.3   | 298/298 | 18.3s    | finish       | **NEW BEST** |
|  972 |   +924.7 | 270318 | +912.2   | 308/308 | 17.6s    | finish       |  |
|  973 |   +926.1 | 261530 | +906.6   | 314/314 | 18.7s    | finish       | **NEW BEST** |
|  974 |   +928.7 | 270759 | +909.4   | 321/321 | 18.1s    | finish       | **NEW BEST** |
|  975 |   +933.2 | 231116 | +926.8   | 254/254 | 14.6s    | finish       |  |
|  976 |   +926.8 | 261830 | +909.0   | 312/312 | 18.2s    | finish       |  |
|  977 |   +864.8 | 271914 | +917.2   | 281/281 | 16.6s    | finish       |  |
|  978 |   +924.5 | 221224 | +911.0   | 298/298 | 17.8s    | finish       |  |
|  979 |   +911.6 | 234502 | +908.3   | 320/320 | 18.3s    | finish       |  |
|  980 |   +935.4 | 259809 | +920.3   | 278/278 | 15.9s    | finish       | **NEW BEST** |
|  981 |   +900.2 | 255180 | +912.5   | 300/300 | 17.5s    | finish       |  |
|  982 |   +931.8 | 261920 | +920.6   | 288/288 | 15.9s    | finish       |  |
|  983 |   +935.9 | 254743 | +910.4   | 305/305 | 17.9s    | finish       |  |
|  984 |   +937.8 | 261264 | +922.4   | 272/272 | 15.5s    | finish       |  |
|  985 |   +912.4 | 257875 | +913.1   | 290/290 | 17.4s    | finish       | **NEW BEST** |
|  986 |   +904.1 | 232895 | +910.4   | 290/290 | 17.9s    | finish       |  |
|  987 |   +912.7 | 230626 | +917.8   | 280/280 | 16.4s    | finish       |  |
|  988 |   +903.0 | 278106 | +917.1   | 284/284 | 16.6s    | finish       |  |
|  989 |   +932.2 | 263730 | +914.5   | 289/289 | 17.1s    | finish       | **NEW BEST** |
|  990 |   +928.2 | 269880 | +918.0   | 279/279 | 16.4s    | finish       | **NEW BEST** |
|  991 |   +928.0 | 262823 | +914.0   | 290/290 | 17.2s    | finish       | **NEW BEST** |
|  992 |   +933.6 | 264812 | +923.7   | 269/269 | 15.3s    | finish       |  |
|  993 |   +928.3 | 265067 | +915.5   | 292/292 | 16.9s    | finish       |  |
|  994 |   +887.4 | 269452 | +921.5   | 279/279 | 15.7s    | finish       |  |
|  995 |   +928.8 | 273548 | +919.3   | 281/281 | 16.1s    | finish       |  |
|  996 |   +933.7 | 269292 | +911.0   | 293/293 | 17.8s    | finish       |  |
|  997 |   +928.0 | 267623 | +915.5   | 290/290 | 16.9s    | finish       | **NEW BEST** |
|  998 |   +939.3 | 251622 | +917.9   | 288/288 | 16.4s    | finish       |  |
|  999 |   +937.2 | 261523 | +926.0   | 273/273 | 14.8s    | finish       |  |
| 1000 |   +904.5 | 276070 | +918.5   | 291/291 | 16.3s    | finish       |  |
## Task Metrics

| Metric | Value |
|--------|-------|
| Best episode return (shaped) | +941.3 |

## Off-track / Termination

| Off-track metric (`crash_threshold_m = 25.0`) | Value |
|--------|-------|
| Episodes that went off track | 1.3% (1/78 sims) |
| Mean off-track step fraction | 0.0% |

| Termination | Rate |
|---------|------|
| Crash (off track / left playfield) | 0.0% (0/78 sims) |
| Lap finished | 96.2% (75/78 sims) |
| Timeout | 3.8% (3/78 sims) |


![Greedy rewards](greedy_rewards.png)

![Greedy action distribution](greedy_action_dist.png)

![Greedy best run](greedy_best_run.png)

![Termination reasons](termination_reasons.png)

![Action histograms](action_histograms.png)

![Speed trace](speed_trace.png)

## Standard score

Gymnasium's own reward (an estimate, marked `~` below, for episodes cut off off-track), over the last 78 recorded training episode(s). Training episodes use exploration noise and the training tracks, so this is not the benchmark: measure that with `python main.py <experiment> --game car_racing --eval`. Population policies (genetic) record one episode per generation, from the best individual.

| Metric | Value |
|--------|-------|
| Estimated episodes (cut off off-track) | 0/78 |
| Mean | +913.3 |
| Median | +915.8 |
| Best | +926.9 |
| Share at 900 or more | 96.2% |
| Laps completed | 96.2% (75/78) |
| Lap time, mean / best | 16.8s / 14.6s |

Mean against the 900 line: **solved**

![Standard score](standard_score.png)

## Reward Moving Average

Mean reward over the last 78 episode(s): **+922.3**

![Reward moving average](reward_moving_average.png)

## Additional Plots

![Reward trajectory](reward_trajectory.png)
