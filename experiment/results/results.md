# Experiment: gs_car_racing_cmaes_v2

**Game:** CarRacing-v3

## Timings

- **Start:** 2027-01-01 09:43:45
- **End:** 2027-01-01 11:34:03
- **Total runtime:** 1h 50m 18.1s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 50m 17.1s |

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

Best reward: **+941.0**

| Sim  | Reward   | Steps  | Standard | Tiles   | Lap time | Reason       | Result       |
|------|----------|--------|----------|---------|----------|--------------|-------------|
|  786 |   +922.9 | 270602 | +904.1   | 290/290 | 19.2s    | finish       |  |
|  787 |   +858.8 | 269884 | +872.4   | 317/326 | —        | timeout      |  |
|  788 |   +909.6 | 275920 | +901.8   | 317/317 | 19.6s    | finish       | **NEW BEST** |
|  789 |   +845.7 | 281619 | +874.9   | 311/319 | —        | timeout      | **NEW BEST** |
|  790 |   +932.5 | 268727 | +909.6   | 305/305 | 18.1s    | finish       |  |
|  791 |   +901.0 | 271188 | +802.4   | 296/328 | —        | timeout      |  |
|  792 |   +936.7 | 260688 | +915.4   | 292/292 | 16.9s    | finish       |  |
|  793 |   +897.4 | 284082 | +915.2   | 281/281 | 17.0s    | finish       |  |
|  794 |   +921.0 | 273946 | +901.8   | 294/294 | 19.6s    | finish       | **NEW BEST** |
|  795 |   +938.3 | 263678 | +913.1   | 302/302 | 17.4s    | finish       | **NEW BEST** |
|  796 |   +930.8 | 268073 | +905.0   | 297/297 | 19.0s    | finish       |  |
|  797 |   +899.6 | 277342 | +900.1   | 306/306 | 20.0s    | finish       | **NEW BEST** |
|  798 |   +924.2 | 266904 | +914.0   | 286/286 | 17.2s    | finish       | **NEW BEST** |
|  799 |   +868.0 | 243870 | +911.1   | 307/307 | 17.8s    | finish       |  |
|  800 |   +909.6 | 272353 | +881.8   | 323/329 | —        | timeout      |  |
|  801 |   +929.4 | 267476 | +920.5   | 275/275 | 15.9s    | finish       | **NEW BEST** |
|  802 |   +926.3 | 272746 | +915.5   | 287/287 | 16.9s    | finish       | **NEW BEST** |
|  803 |   +910.3 | 275149 | +917.2   | 277/277 | 16.6s    | finish       | **NEW BEST** |
|  804 |   +892.8 | 267288 | +916.1   | 302/302 | 16.8s    | finish       | **NEW BEST** |
|  805 |   +918.7 | 273204 | +910.0   | 296/296 | 18.0s    | finish       |  |
|  806 |   +850.8 | 284867 | +917.2   | 270/270 | 16.6s    | finish       | **NEW BEST** |
|  807 |   +894.7 | 280116 | +806.3   | 300/331 | —        | timeout      | **NEW BEST** |
|  808 |   +898.8 | 287400 | +909.8   | 308/308 | 18.0s    | finish       |  |
|  809 |   +909.5 | 266172 | +915.6   | 292/292 | 16.9s    | finish       | **NEW BEST** |
|  810 |   +900.6 | 279102 | +872.7   | 321/330 | —        | timeout      | **NEW BEST** |
|  811 |   +930.8 | 272246 | +917.1   | 282/282 | 16.6s    | finish       | **NEW BEST** |
|  812 |   +907.2 | 244107 | +920.2   | 278/278 | 16.0s    | finish       |  |
|  813 |   +908.4 | 271650 | +901.4   | 342/342 | 19.7s    | finish       |  |
|  814 |   +905.2 | 275744 | +867.4   | 297/307 | —        | timeout      | **NEW BEST** |
|  815 |   +918.5 | 282267 | +907.3   | 309/309 | 18.5s    | finish       | **NEW BEST** |
|  816 |   +931.1 | 269433 | +914.8   | 289/289 | 17.0s    | finish       |  |
|  817 |   +919.3 | 262806 | +919.3   | 269/269 | 16.1s    | finish       |  |
|  818 |   +931.4 | 266619 | +920.0   | 287/287 | 16.0s    | finish       |  |
|  819 |   +840.1 | 287824 | +699.3   | 239/299 | —        | timeout      |  |
|  820 |   +887.7 | 279157 | +890.4   | 309/312 | —        | timeout      |  |
|  821 |   +932.9 | 272065 | +911.3   | 301/301 | 17.7s    | finish       |  |
|  822 |   +929.8 | 266858 | +917.8   | 261/261 | 16.4s    | finish       | **NEW BEST** |
|  823 |   +912.7 | 268320 | +908.8   | 287/287 | 18.2s    | finish       | **NEW BEST** |
|  824 |   +910.6 | 265236 | +929.3   | 249/249 | 14.1s    | finish       |  |
|  825 |   +871.4 | 278146 | +874.7   | 308/316 | —        | timeout      |  |
|  826 |   +930.8 | 267722 | +902.2   | 316/316 | 19.6s    | finish       |  |
|  827 |   +926.1 | 271004 | +908.9   | 313/313 | 18.2s    | finish       |  |
|  828 |   +924.8 | 273803 | +922.6   | 271/271 | 15.5s    | finish       |  |
|  829 |   +924.6 | 273458 | +905.9   | 310/310 | 18.8s    | finish       |  |
|  830 |   +935.4 | 261203 | +917.0   | 266/266 | 16.6s    | finish       | **NEW BEST** |
|  831 |   +888.3 | 285083 | +922.1   | 274/274 | 15.6s    | finish       | **NEW BEST** |
|  832 |   +938.6 | 259029 | +914.8   | 290/290 | 17.0s    | finish       |  |
|  833 |   +938.7 | 254631 | +929.6   | 251/251 | 14.1s    | finish       | **NEW BEST** |
|  834 |   +904.6 | 269083 | +918.2   | 281/281 | 16.4s    | finish       |  |
|  835 |   +927.2 | 237046 | +909.0   | 299/299 | 18.2s    | finish       |  |
|  836 |   +926.4 | 273494 | +909.8   | 291/291 | 18.0s    | finish       |  |
|  837 |   +931.0 | 265935 | +926.0   | 262/262 | 14.8s    | finish       | **NEW BEST** |
|  838 |   +893.9 | 269901 | +913.0   | 286/286 | 17.4s    | finish       |  |
|  839 |   +887.7 | 243380 | +908.8   | 297/297 | 18.2s    | finish       |  |
|  840 |   +906.3 | 270596 | +919.2   | 257/257 | 16.2s    | finish       |  |
|  841 |   +934.2 | 261518 | +917.0   | 288/288 | 16.6s    | finish       |  |
|  842 |   +931.3 | 269341 | +911.6   | 306/306 | 17.7s    | finish       |  |
|  843 |   +903.3 | 271893 | +856.8   | 288/301 | —        | timeout      |  |
|  844 |   +894.8 | 278453 | +920.4   | 240/240 | 15.9s    | finish       |  |
|  845 |   +933.5 | 261292 | +917.2   | 276/276 | 16.6s    | finish       |  |
|  846 |   +933.0 | 266079 | +929.6   | 252/252 | 14.1s    | finish       |  |
|  847 |   +912.7 | 236426 | +913.6   | 290/290 | 17.3s    | finish       |  |
|  848 |   +930.9 | 231674 | +917.9   | 277/277 | 16.4s    | finish       |  |
|  849 |   +933.7 | 263517 | +920.8   | 254/254 | 15.8s    | finish       |  |
|  850 |   +912.8 | 264753 | +902.9   | 296/296 | 19.4s    | finish       |  |
|  851 |   +906.2 | 271777 | +914.7   | 299/299 | 17.1s    | finish       | **NEW BEST** |
|  852 |   +919.6 | 269658 | +905.9   | 305/305 | 18.8s    | finish       | **NEW BEST** |
|  853 |   +921.6 | 281510 | +900.7   | 301/301 | 19.9s    | finish       | **NEW BEST** |
|  854 |   +907.1 | 277858 | +908.0   | 282/282 | 18.4s    | finish       | **NEW BEST** |
|  855 |   +914.2 | 271897 | +911.6   | 273/273 | 17.7s    | finish       |  |
|  856 |   +909.2 | 259028 | +916.6   | 278/278 | 16.7s    | finish       |  |
|  857 |   +916.0 | 269683 | +925.0   | 255/255 | 15.0s    | finish       |  |
|  858 |   +923.8 | 267969 | +911.5   | 275/275 | 17.7s    | finish       | **NEW BEST** |
|  859 |   +922.6 | 275985 | +915.7   | 286/286 | 16.9s    | finish       | **NEW BEST** |
|  860 |   +884.9 | 278724 | +906.4   | 308/308 | 18.7s    | finish       |  |
|  861 |   +888.7 | 251421 | +909.1   | 305/305 | 18.2s    | finish       |  |
|  862 |   +928.5 | 271648 | +922.3   | 257/257 | 15.5s    | finish       | **NEW BEST** |
|  863 |   +919.3 | 278273 | +914.8   | 286/286 | 17.0s    | finish       | **NEW BEST** |
|  864 |   +911.7 | 235362 | +909.3   | 296/296 | 18.1s    | finish       |  |
|  865 |   +907.4 | 273599 | +913.9   | 284/284 | 17.2s    | finish       |  |
|  866 |   +902.2 | 240753 | +919.3   | 271/271 | 16.1s    | finish       |  |
|  867 |   +922.2 | 273458 | +909.6   | 302/302 | 18.1s    | finish       |  |
|  868 |   +900.8 | 282546 | +907.4   | 317/317 | 18.5s    | finish       |  |
|  869 |   +922.3 | 240805 | +912.4   | 291/291 | 17.5s    | finish       |  |
|  870 |   +908.0 | 269679 | +902.5   | 306/306 | 19.5s    | finish       |  |
|  871 |   +931.9 | 263263 | +912.7   | 309/309 | 17.5s    | finish       |  |
|  872 |   +874.7 | 245701 | +908.2   | 299/299 | 18.4s    | finish       |  |
|  873 |   +941.0 | 258962 | +914.6   | 300/300 | 17.1s    | finish       |  |
|  874 |   +927.4 | 261435 | +920.4   | 283/283 | 15.9s    | finish       |  |
|  875 |   +930.2 | 262254 | +919.2   | 272/272 | 16.2s    | finish       | **NEW BEST** |
|  876 |   +921.8 | 274181 | +918.4   | 289/289 | 16.3s    | finish       |  |
|  877 |   +932.8 | 270449 | +923.8   | 274/274 | 15.2s    | finish       | **NEW BEST** |
|  878 |   +925.2 | 262416 | +919.4   | 267/267 | 16.1s    | finish       | **NEW BEST** |
|  879 |   +901.7 | 279598 | +903.3   | 312/312 | 19.3s    | finish       |  |
|  880 |   +876.4 | 279978 | +901.6   | 326/326 | 19.7s    | finish       |  |
|  881 |   +887.9 | 283866 | +919.7   | 255/255 | 16.1s    | finish       |  |
|  882 |   +922.3 | 278233 | +902.5   | 331/331 | 19.5s    | finish       |  |
|  883 |   +884.5 | 273752 | +902.7   | 318/318 | 19.5s    | finish       | **NEW BEST** |
|  884 |   +936.2 | 263001 | +919.9   | 274/274 | 16.0s    | finish       | **NEW BEST** |
|  885 |   +928.3 | 262297 | +921.0   | 264/264 | 15.8s    | finish       |  |
|  886 |   +910.6 | 231629 | +905.6   | 311/311 | 18.9s    | finish       |  |
|  887 |   +938.4 | 262786 | +914.7   | 299/299 | 17.1s    | finish       |  |
|  888 |   +876.5 | 275649 | +919.0   | 275/275 | 16.2s    | finish       |  |
|  889 |   +933.0 | 268242 | +915.9   | 277/277 | 16.8s    | finish       |  |
|  890 |   +928.6 | 271610 | +916.3   | 287/287 | 16.7s    | finish       |  |
|  891 |   +885.4 | 271229 | +916.7   | 280/280 | 16.7s    | finish       | **NEW BEST** |
|  892 |   +900.5 | 286159 | +909.8   | 313/313 | 18.0s    | finish       | **NEW BEST** |
|  893 |   +933.9 | 260947 | +918.3   | 281/281 | 16.3s    | finish       |  |
|  894 |   +931.3 | 268651 | +920.0   | 287/287 | 16.0s    | finish       |  |
|  895 |   +892.6 | 264859 | +913.2   | 273/273 | 17.4s    | finish       | **NEW BEST** |
|  896 |   +910.9 | 262351 | +903.0   | 329/329 | 19.4s    | finish       |  |
|  897 |   +934.8 | 260092 | +924.1   | 265/265 | 15.2s    | finish       |  |
|  898 |   +934.5 | 255662 | +925.7   | 254/254 | 14.9s    | finish       | **NEW BEST** |
|  899 |   +931.5 | 269386 | +926.7   | 266/266 | 14.7s    | finish       | **NEW BEST** |
|  900 |   +908.7 | 261198 | +918.4   | 270/270 | 16.3s    | finish       | **NEW BEST** |
|  901 |   +928.3 | 261960 | +918.1   | 284/284 | 16.4s    | finish       |  |
|  902 |   +906.5 | 274600 | +911.6   | 286/286 | 17.7s    | finish       |  |
|  903 |   +930.0 | 266378 | +918.2   | 290/290 | 16.4s    | finish       |  |
|  904 |   +926.1 | 268598 | +915.1   | 291/291 | 17.0s    | finish       |  |
|  905 |   +925.4 | 273947 | +911.6   | 304/304 | 17.7s    | finish       |  |
|  906 |   +922.2 | 269295 | +919.7   | 264/264 | 16.1s    | finish       | **NEW BEST** |
|  907 |   +924.5 | 273679 | +909.0   | 319/319 | 18.2s    | finish       |  |
|  908 |   +940.4 | 257996 | +917.4   | 288/288 | 16.5s    | finish       |  |
|  909 |   +924.5 | 271348 | +919.5   | 278/278 | 16.1s    | finish       |  |
|  910 |   +887.8 | 271732 | +909.6   | 292/292 | 18.1s    | finish       | **NEW BEST** |
|  911 |   +927.5 | 235793 | +903.6   | 323/323 | 19.3s    | finish       |  |
|  912 |   +925.3 | 267271 | +924.1   | 255/255 | 15.2s    | finish       |  |
|  913 |   +900.6 | 279607 | +919.3   | 284/284 | 16.1s    | finish       | **NEW BEST** |
|  914 |   +924.6 | 276909 | +917.1   | 288/288 | 16.6s    | finish       |  |
|  915 |   +922.9 | 275129 | +924.1   | 262/262 | 15.2s    | finish       |  |
|  916 |   +936.5 | 263665 | +923.4   | 275/275 | 15.3s    | finish       |  |
|  917 |   +925.0 | 229320 | +900.3   | 311/311 | 19.9s    | finish       |  |
|  918 |   +937.9 | 260568 | +916.6   | 289/289 | 16.7s    | finish       | **NEW BEST** |
|  919 |   +932.3 | 269827 | +917.1   | 285/285 | 16.6s    | finish       |  |
|  920 |   +914.1 | 274953 | +884.1   | 310/315 | —        | timeout      | **NEW BEST** |
|  921 |   +922.4 | 272067 | +913.1   | 298/298 | 17.4s    | finish       | **NEW BEST** |
|  922 |   +936.0 | 263212 | +929.0   | 254/254 | 14.2s    | finish       | **NEW BEST** |
## Task Metrics

| Metric | Value |
|--------|-------|
| Best episode return (shaped) | +941.0 |

## Off-track / Termination

| Off-track metric (`crash_threshold_m = 25.0`) | Value |
|--------|-------|
| Episodes that went off track | 0.0% (0/137 sims) |
| Mean off-track step fraction | 0.0% |

| Termination | Rate |
|---------|------|
| Crash (off track / left playfield) | 0.0% (0/137 sims) |
| Lap finished | 91.2% (125/137 sims) |
| Timeout | 8.8% (12/137 sims) |


![Greedy rewards](greedy_rewards.png)

![Greedy action distribution](greedy_action_dist.png)

![Greedy best run](greedy_best_run.png)

![Termination reasons](termination_reasons.png)

![Action histograms](action_histograms.png)

![Speed trace](speed_trace.png)

## Standard score

Gymnasium's own reward (an estimate, marked `~` below, for episodes cut off off-track), over the last 100 recorded training episode(s). Training episodes use exploration noise and the training tracks, so this is not the benchmark: measure that with `python main.py <experiment> --game car_racing --eval`. Population policies (genetic) record one episode per generation, from the best individual.

| Metric | Value |
|--------|-------|
| Estimated episodes (cut off off-track) | 0/100 |
| Mean | +913.6 |
| Median | +915.4 |
| Best | +929.6 |
| Share at 900 or more | 97.0% |
| Laps completed | 97.0% (97/100) |
| Lap time, mean / best | 17.0s / 14.1s |

Mean against the 900 line: **solved**

![Standard score](standard_score.png)

## Reward Moving Average

Mean reward over the last 100 episode(s): **+917.3**

![Reward moving average](reward_moving_average.png)

## Additional Plots

![Reward trajectory](reward_trajectory.png)
