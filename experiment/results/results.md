# Experiment: gs_sac_a03_gold

**Track:** a03_centerline

## Timings

- **Start:** 2027-01-02 09:20:55
- **End:** 2027-01-02 10:35:01
- **Total runtime:** 1h 14m 06.0s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 14m 04.0s |

## Run Parameters

### Code Version

`0.10.12`

### Training

| Parameter | Value |
|-----------|-------|
| track | a03_centerline |
| speed | 5.0 |
| in_game_episode_s | 40.0 |
| n_sims | 1 |
| patience | 0 |
| n_lidar_rays | 0 |
| policy_type | sac |
| action_window_ticks | 5 |
| decision_offset_pct | 0.75 |
| policy_params | {'total_timesteps': 2000000, 'warm_start_from': 'experiments/tmnf/sac/a03_centerline/tmnf-sac-a03-source', 'warm_start_model': 'final', 'learning_rate': 0.0001, 'buffer_size': 750000, 'batch_size': 256, 'learning_starts': 5000, 'train_freq': 1, 'tau': 0.005, 'gamma': 0.99, 'checkpoint_freq': 15000} |

### Reward Config

| Parameter | Value |
|-----------|-------|
| progress_weight | 2000.0 |
| centerline_weight | 0.0 |
| centerline_exp | 2.0 |
| speed_weight | 0.0084 |
| step_penalty | -0.01 |
| finish_bonus | 1000.0 |
| finish_time_weight | -30.0 |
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

![Accel / brake share over training](action_mix_trend.png)

![Best lap race trace](best_lap_trace.png)

## Greedy Phase

Best reward: **+5809.4**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
|  672 |  +1440.3 | 0.345    | —           | 7.24m   | timeout      |  |
|  673 |  +2507.0 | 0.664    | —           | 5.52m   | timeout      |  |
|  674 |  +3305.9 | 0.935    | —           | 5.68m   | timeout      |  |
|  675 |  +2902.0 | 0.804    | —           | 7.41m   | timeout      |  |
|  676 |  +2931.4 | 0.829    | —           | 7.07m   | timeout      |  |
|  677 |  +2224.6 | 0.595    | —           | 7.78m   | timeout      |  |
|  678 |  +4256.9 | 0.027    | 38.5s       | 4.70m   | timeout      |  |
|  679 |  +2294.2 | 0.627    | —           | 4.10m   | timeout      |  |
|  680 |   +259.0 | 0.048    | —           | 5.58m   | no_progress  |  |
|  681 |  +2761.5 | 0.762    | —           | 7.67m   | timeout      |  |
|  682 |  +3170.0 | 0.893    | —           | 6.29m   | timeout      |  |
|  683 |  +3017.8 | 0.858    | —           | 5.65m   | crash        |  |
|  684 |  +4328.5 | 0.038    | 35.1s       | 5.77m   | timeout      |  |
|  685 |  +2733.0 | 0.745    | —           | 7.25m   | timeout      |  |
|  686 |  +1700.9 | 0.450    | —           | 7.22m   | no_progress  |  |
|  687 |  +3306.3 | 0.942    | —           | 6.21m   | timeout      |  |
|  688 |  +3086.4 | 0.860    | —           | 6.04m   | timeout      |  |
|  689 |  +3041.8 | 0.867    | —           | 4.93m   | crash        |  |
|  690 |  +3401.8 | 0.946    | —           | 6.13m   | timeout      |  |
|  691 |  +2301.7 | 0.618    | —           | 7.42m   | timeout      |  |
|  692 |  +3082.9 | 0.874    | —           | 7.90m   | timeout      |  |
|  693 |  +4136.1 | 0.004    | 39.3s       | 5.58m   | timeout      |  |
|  694 |  +4108.1 | 0.001    | 39.7s       | 5.44m   | timeout      |  |
|  695 |  +2933.1 | 0.816    | —           | 7.65m   | timeout      |  |
|  696 |  +2829.5 | 0.776    | —           | 5.10m   | timeout      |  |
|  697 |  +3157.2 | 0.890    | —           | 6.58m   | timeout      |  |
|  698 |  +3046.6 | 0.883    | —           | 6.27m   | timeout      |  |
|  699 |  +3340.2 | 0.928    | —           | 7.20m   | timeout      |  |
|  700 |  +1561.2 | 0.407    | —           | 6.84m   | no_progress  |  |
|  701 |  +2322.8 | 0.617    | —           | 8.14m   | timeout      |  |
|  702 |  +3016.6 | 0.825    | —           | 5.69m   | no_progress  |  |
|  703 |  +2093.2 | 0.546    | —           | 6.86m   | timeout      |  |
|  704 |  +2180.6 | 0.611    | —           | 3.84m   | no_progress  |  |
|  705 |  +4067.8 | 0.959    | 40.0s       | 6.03m   | finish       |  |
|  706 |  +5370.8 | 0.271    | 28.4s       | 3.44m   | timeout      |  |
|  707 |  +3043.8 | 0.825    | —           | 5.89m   | timeout      |  |
|  708 |  +3331.7 | 0.939    | —           | 5.77m   | timeout      |  |
|  709 |  +3279.8 | 0.936    | —           | 6.34m   | no_progress  |  |
|  710 |  +3292.9 | 0.937    | —           | 5.61m   | timeout      |  |
|  711 |  +3081.7 | 0.865    | —           | 5.94m   | timeout      |  |
|  712 |  +3178.6 | 0.906    | —           | 6.83m   | timeout      |  |
|  713 |  +3180.8 | 0.898    | —           | 7.09m   | timeout      |  |
|  714 |   +644.3 | 0.166    | —           | 9.64m   | crash        |  |
|  715 |  +2954.0 | 0.826    | —           | 6.95m   | timeout      |  |
|  716 |  +2566.3 | 0.688    | —           | 6.59m   | timeout      |  |
|  717 |  +4419.1 | 0.052    | 37.1s       | 4.47m   | timeout      |  |
|  718 |  +3045.0 | 0.856    | —           | 6.65m   | timeout      |  |
|  719 |  +2929.0 | 0.807    | —           | 6.12m   | timeout      |  |
|  720 |  +2889.9 | 0.788    | —           | 7.04m   | timeout      |  |
|  721 |  +3038.2 | 0.858    | —           | 6.44m   | timeout      |  |
|  722 |  +4171.6 | 0.004    | 39.0s       | 4.58m   | timeout      |  |
|  723 |  +3289.2 | 0.908    | —           | 5.12m   | timeout      |  |
|  724 |  +3158.3 | 0.889    | —           | 5.92m   | timeout      |  |
|  725 |  +2960.5 | 0.826    | —           | 7.05m   | timeout      |  |
|  726 |  +2500.1 | 0.668    | —           | 5.92m   | timeout      |  |
|  727 |  +3131.7 | 0.897    | —           | 7.46m   | no_progress  |  |
|  728 |  +3345.5 | 0.944    | —           | 5.44m   | timeout      |  |
|  729 |  +1668.8 | 0.411    | —           | 7.33m   | timeout      |  |
|  730 |  +2960.5 | 0.815    | —           | 5.30m   | timeout      |  |
|  731 |  +2564.1 | 0.710    | —           | 6.80m   | timeout      |  |
|  732 |  +2738.9 | 0.738    | —           | 6.70m   | timeout      |  |
|  733 |  +1737.6 | 0.446    | —           | 6.06m   | no_progress  |  |
|  734 |  +3001.9 | 0.825    | —           | 6.32m   | timeout      |  |
|  735 |  +3147.2 | 0.900    | —           | 6.08m   | timeout      |  |
|  736 |  +3009.2 | 0.834    | —           | 4.94m   | timeout      |  |
|  737 |  +4470.1 | 0.068    | 36.0s       | 4.29m   | timeout      |  |
|  738 |  +2981.5 | 0.814    | —           | 5.38m   | timeout      |  |
|  739 |  +2831.7 | 0.788    | —           | 7.60m   | timeout      |  |
|  740 |   +988.4 | 0.259    | —           | 7.64m   | crash        |  |
|  741 |  +1615.2 | 0.434    | —           | 6.30m   | no_progress  |  |
|  742 |  +3038.5 | 0.851    | —           | 4.86m   | timeout      |  |
|  743 |  +3268.3 | 0.922    | —           | 4.41m   | timeout      |  |
|  744 |  +3161.7 | 0.867    | —           | 6.25m   | crash        |  |
|  745 |  +4337.5 | 0.020    | 34.9s       | 3.76m   | timeout      |  |
|  746 |  +3330.4 | 0.940    | —           | 6.54m   | timeout      |  |
|  747 |  +2913.7 | 0.804    | —           | 4.52m   | timeout      |  |
|  748 |  +1878.6 | 0.504    | —           | 4.17m   | no_progress  |  |
|  749 |  +1530.7 | 0.413    | —           | 4.24m   | no_progress  |  |
|  750 |  +3189.8 | 0.881    | —           | 5.53m   | timeout      |  |
|  751 |  +4391.8 | 0.048    | 35.1s       | 4.63m   | timeout      |  |
|  752 |  +4793.3 | 0.153    | 33.3s       | 4.14m   | timeout      |  |
|  753 |  +1622.8 | 0.430    | —           | 5.17m   | no_progress  |  |
|  754 |  +3044.4 | 0.835    | —           | 6.89m   | timeout      |  |
|  755 |  +2406.7 | 0.648    | —           | 5.38m   | no_progress  |  |
|  756 |  +3097.4 | 0.871    | —           | 6.04m   | timeout      |  |
|  757 |  +2745.5 | 0.757    | —           | 6.29m   | timeout      |  |
|  758 |  +1876.6 | 0.488    | —           | 5.99m   | no_progress  |  |
|  759 |  +2846.4 | 0.793    | —           | 7.08m   | timeout      |  |
|  760 |  +3341.2 | 0.965    | —           | 6.44m   | timeout      |  |
|  761 |  +1584.7 | 0.423    | —           | 7.27m   | no_progress  |  |
|  762 |  +3215.1 | 0.904    | —           | 5.12m   | timeout      |  |
|  763 |  +3175.3 | 0.870    | —           | 6.46m   | timeout      |  |
|  764 |  +3101.9 | 0.897    | —           | 7.87m   | timeout      |  |
|  765 |   +367.6 | 0.084    | —           | 9.06m   | crash        |  |
|  766 |  +1406.2 | 0.383    | —           | 7.38m   | no_progress  |  |
|  767 |  +3073.6 | 0.851    | —           | 4.08m   | crash        |  |
|  768 |  +1963.6 | 0.523    | —           | 7.37m   | timeout      |  |
|  769 |  +2756.0 | 0.750    | —           | 4.95m   | timeout      |  |
|  770 |  +2267.5 | 0.608    | —           | 8.73m   | timeout      |  |
|  771 |  +2392.0 | 0.650    | —           | 8.76m   | timeout      |  |
|  772 |  +2944.4 | 0.825    | —           | 6.04m   | timeout      |  |
|  773 |  +2241.1 | 0.600    | —           | 6.24m   | timeout      |  |
|  774 |  +1883.4 | 0.510    | —           | 7.11m   | timeout      |  |
|  775 |  +3303.5 | 0.914    | —           | 6.34m   | timeout      |  |
|  776 |  +4731.7 | 0.144    | 33.8s       | 4.08m   | timeout      |  |
|  777 |  +3280.6 | 0.906    | —           | 6.19m   | timeout      |  |
|  778 |  +3342.5 | 0.956    | —           | 7.18m   | timeout      |  |
|  779 |   +137.8 | 0.028    | —           | 6.12m   | no_progress  |  |
|  780 |  +3264.0 | 0.923    | —           | 7.17m   | timeout      |  |
|  781 |  +3337.4 | 0.935    | —           | 6.26m   | timeout      |  |
|  782 |  +3102.4 | 0.853    | —           | 4.94m   | timeout      |  |
|  783 |  +2817.6 | 0.773    | —           | 7.87m   | timeout      |  |
|  784 |  +1624.7 | 0.417    | —           | 5.83m   | no_progress  |  |
|  785 |  +3348.9 | 0.944    | —           | 5.80m   | timeout      |  |
|  786 |  +5210.8 | 0.247    | 30.7s       | 5.35m   | timeout      |  |
|  787 |  +2972.5 | 0.843    | —           | 7.45m   | timeout      |  |
|  788 |  +4582.4 | 0.078    | 31.0s       | 4.08m   | timeout      |  |
|  789 |  +2454.5 | 0.659    | —           | 6.00m   | timeout      |  |
|  790 |  +3474.3 | 1.000    | —           | 6.04m   | crash        |  |
|  791 |  +3236.9 | 0.918    | —           | 5.46m   | timeout      |  |
|  792 |  +3041.2 | 0.854    | —           | 9.69m   | timeout      |  |
|  793 |  +3020.8 | 0.848    | —           | 7.51m   | crash        |  |
|  794 |  +1950.1 | 0.564    | —           | 6.72m   | no_progress  |  |
|  795 |  +3030.1 | 0.858    | —           | 8.17m   | timeout      |  |
|  796 |  +2335.1 | 0.646    | —           | 5.85m   | no_progress  |  |
|  797 |  +2970.3 | 0.817    | —           | 5.28m   | timeout      |  |
|  798 |  +4795.8 | 0.143    | 33.2s       | 4.52m   | timeout      |  |
|  799 |  +2681.8 | 0.737    | —           | 6.35m   | timeout      |  |
|  800 |  +4269.1 | 0.023    | 37.0s       | 4.10m   | timeout      |  |
|  801 |  +3517.7 | 1.000    | —           | 6.06m   | crash        |  |
|  802 |  +3120.4 | 0.871    | —           | 8.02m   | no_progress  |  |
|  803 |  +4358.6 | 0.042    | 35.9s       | 4.87m   | timeout      |  |
|  804 |   +110.1 | 0.025    | —           | 4.53m   | no_progress  |  |
|  805 |  +2962.8 | 0.831    | —           | 5.09m   | timeout      |  |
|  806 |  +2791.5 | 0.769    | —           | 6.74m   | timeout      |  |
|  807 |  +3058.1 | 0.868    | —           | 5.72m   | crash        |  |
|  808 |  +1404.6 | 0.323    | —           | 6.54m   | timeout      |  |
|  809 |  +3061.7 | 0.867    | —           | 7.24m   | crash        |  |
|  810 |  +3033.6 | 0.860    | —           | 4.65m   | crash        |  |
|  811 |    +89.0 | 0.022    | —           | 6.38m   | no_progress  |  |
|  812 |  +4633.8 | 0.112    | 33.4s       | 4.54m   | timeout      |  |
|  813 |  +2941.0 | 0.826    | —           | 6.18m   | timeout      |  |
|  814 |  +4480.5 | 0.064    | 33.6s       | 5.09m   | timeout      |  |
|  815 |  +4923.9 | 0.176    | 31.6s       | 4.95m   | timeout      |  |
|  816 |  +3261.4 | 0.922    | —           | 6.27m   | timeout      |  |
|  817 |    +86.0 | 0.027    | —           | 6.88m   | no_progress  |  |
|  818 |  +3276.6 | 0.928    | —           | 6.00m   | timeout      |  |
|  819 |  +4778.8 | 0.128    | 33.1s       | 5.20m   | timeout      |  |
|  820 |  +4120.9 | 0.001    | 39.5s       | 6.18m   | timeout      |  |
|  821 |  +4656.7 | 0.101    | 34.4s       | 6.57m   | timeout      |  |
|  822 |  +4313.8 | 0.025    | 37.7s       | 5.53m   | timeout      |  |
|  823 |  +3178.7 | 0.879    | —           | 6.07m   | timeout      |  |
|  824 |  +5041.7 | 0.177    | 28.4s       | 4.28m   | timeout      |  |
|  825 |  +4131.6 | 0.003    | 39.2s       | 5.98m   | timeout      |  |
|  826 |  +5086.1 | 0.192    | 30.1s       | 4.94m   | timeout      |  |
|  827 |  +3280.6 | 0.932    | —           | 6.73m   | timeout      |  |
|  828 |  +3025.5 | 0.871    | —           | 4.06m   | crash        |  |
|  829 |  +4874.4 | 0.167    | 33.8s       | 5.00m   | timeout      |  |
|  830 |  +5005.3 | 0.178    | 29.2s       | 5.47m   | timeout      |  |
|  831 |  +4997.6 | 0.183    | 29.6s       | 4.01m   | timeout      |  |
|  832 |  +5357.6 | 0.285    | 29.8s       | 3.69m   | timeout      |  |
|  833 |  +2885.6 | 0.806    | —           | 5.54m   | timeout      |  |
|  834 |  +4692.0 | 0.106    | 33.4s       | 4.56m   | timeout      |  |
|  835 |  +3502.8 | 1.000    | —           | 6.97m   | crash        |  |
|  836 |  +3273.3 | 0.919    | —           | 6.20m   | timeout      |  |
|  837 |  +3054.9 | 0.859    | —           | 6.45m   | crash        |  |
|  838 |  +4859.1 | 0.144    | 30.5s       | 5.23m   | timeout      |  |
|  839 |  +3113.6 | 0.871    | —           | 6.07m   | crash        |  |
|  840 |  +5423.5 | 0.291    | 28.8s       | 5.10m   | timeout      |  |
|  841 |  +3549.7 | 1.000    | —           | 7.61m   | crash        |  |
|  842 |  +2756.5 | 0.782    | —           | 6.88m   | timeout      |  |
|  843 |  +4172.7 | 0.006    | 40.0s       | 6.02m   | timeout      |  |
|  844 |  +3250.8 | 0.931    | —           | 5.49m   | timeout      |  |
|  845 |  +4992.4 | 0.189    | 30.9s       | 3.75m   | timeout      |  |
|  846 |  +3282.5 | 0.911    | —           | 6.76m   | timeout      |  |
|  847 |  +4434.9 | 0.055    | 36.6s       | 5.72m   | timeout      |  |
|  848 |  +3347.7 | 0.935    | —           | 6.16m   | timeout      |  |
|  849 |  +3221.3 | 0.914    | —           | 6.29m   | timeout      |  |
|  850 |  +3276.7 | 0.909    | —           | 5.47m   | timeout      |  |
|  851 |  +3159.2 | 0.869    | —           | 6.38m   | timeout      |  |
|  852 |  +4602.2 | 0.072    | 30.4s       | 3.86m   | timeout      |  |
|  853 |  +4294.5 | 0.038    | 37.3s       | 5.45m   | timeout      |  |
|  854 |  +4670.2 | 0.099    | 31.9s       | 4.66m   | timeout      |  |
|  855 |  +4998.4 | 0.191    | 31.5s       | 4.53m   | timeout      |  |
|  856 |  +4299.5 | 0.039    | 36.9s       | 5.60m   | timeout      |  |
|  857 |  +3257.8 | 0.928    | —           | 6.69m   | timeout      |  |
|  858 |  +3373.5 | 0.948    | —           | 7.63m   | timeout      |  |
|  859 |  +3372.7 | 0.956    | —           | 6.94m   | no_progress  |  |
|  860 |  +5289.6 | 0.247    | 29.8s       | 6.11m   | timeout      |  |
|  861 |  +2084.5 | 0.548    | —           | 6.85m   | timeout      |  |
|  862 |  +4454.1 | 0.056    | 36.0s       | 5.47m   | timeout      |  |
|  863 |  +3332.3 | 0.942    | —           | 5.74m   | timeout      |  |
|  864 |  +4751.9 | 0.115    | 32.5s       | 4.23m   | timeout      |  |
|  865 |  +3493.3 | 1.000    | —           | 7.61m   | crash        |  |
|  866 |  +3004.1 | 0.839    | —           | 6.19m   | timeout      |  |
|  867 |  +1506.2 | 0.395    | —           | 4.44m   | no_progress  |  |
|  868 |  +4245.9 | 0.022    | 38.2s       | 4.82m   | timeout      |  |
|  869 |  +4264.1 | 0.026    | 36.3s       | 4.49m   | timeout      |  |
|  870 |  +3500.1 | 1.000    | —           | 7.83m   | crash        |  |
|  871 |  +4270.5 | 0.021    | 37.5s       | 5.41m   | timeout      |  |
|  872 |  +3385.4 | 0.951    | —           | 4.11m   | timeout      |  |
|  873 |  +3140.2 | 0.909    | —           | 5.04m   | no_progress  |  |
|  874 |  +2994.6 | 0.836    | —           | 5.62m   | timeout      |  |
|  875 |  +3519.3 | 0.998    | —           | 8.02m   | timeout      |  |
|  876 |  +5053.6 | 0.210    | 31.4s       | 4.20m   | timeout      |  |
|  877 |  +3137.1 | 0.878    | —           | 6.62m   | timeout      |  |
|  878 |  +4591.3 | 0.093    | 35.5s       | 5.84m   | timeout      |  |
|  879 |  +3246.4 | 0.905    | —           | 6.99m   | timeout      |  |
|  880 |  +3123.8 | 0.876    | —           | 6.44m   | timeout      |  |
|  881 |  +4632.8 | 0.095    | 32.5s       | 3.71m   | timeout      |  |
|  882 |  +3219.9 | 0.894    | —           | 5.51m   | timeout      |  |
|  883 |  +3535.2 | 1.000    | —           | 7.78m   | crash        |  |
|  884 |  +3252.5 | 0.931    | —           | 7.94m   | timeout      |  |
|  885 |  +4533.5 | 0.082    | 34.1s       | 5.36m   | timeout      |  |
|  886 |  +5237.5 | 0.229    | 30.4s       | 4.87m   | timeout      |  |
|  887 |  +1598.0 | 0.425    | —           | 6.89m   | no_progress  |  |
|  888 |  +2940.3 | 0.800    | —           | 5.43m   | timeout      |  |
|  889 |  +3063.4 | 0.870    | —           | 7.72m   | crash        |  |
|  890 |  +4784.6 | 0.139    | 34.2s       | 4.48m   | timeout      |  |
|  891 |  +2667.4 | 0.728    | —           | 4.61m   | timeout      |  |
|  892 |  +2717.9 | 0.775    | —           | 5.87m   | timeout      |  |
|  893 |  +3075.5 | 0.859    | —           | 5.29m   | timeout      |  |
|  894 |  +5161.9 | 0.215    | 28.8s       | 4.89m   | timeout      |  |
|  895 |  +5374.6 | 0.283    | 29.3s       | 4.08m   | timeout      |  |
|  896 |  +4977.2 | 0.143    | 27.9s       | 3.95m   | timeout      |  |
|  897 |  +4514.6 | 0.068    | 35.1s       | 5.37m   | timeout      |  |
|  898 |  +4233.2 | 0.023    | 38.3s       | 4.47m   | timeout      |  |
|  899 |  +3203.8 | 0.912    | —           | 7.74m   | no_progress  |  |
|  900 |  +3039.6 | 0.863    | —           | 4.83m   | timeout      |  |
|  901 |  +4082.0 | 0.001    | 39.7s       | 4.16m   | timeout      |  |
|  902 |  +3155.6 | 0.891    | —           | 5.11m   | timeout      |  |
|  903 |  +4758.4 | 0.146    | 33.2s       | 4.37m   | timeout      |  |
|  904 |  +4348.9 | 0.041    | 36.4s       | 5.78m   | timeout      |  |
|  905 |  +2723.5 | 0.773    | —           | 7.16m   | timeout      |  |
|  906 |  +5097.0 | 0.196    | 30.4s       | 5.49m   | timeout      |  |
|  907 |  +5036.9 | 0.194    | 32.4s       | 5.79m   | timeout      |  |
|  908 |  +3486.2 | 1.000    | —           | 8.66m   | timeout      |  |
|  909 |  +3210.1 | 0.926    | —           | 5.39m   | no_progress  |  |
|  910 |  +4292.5 | 0.035    | 36.6s       | 3.98m   | timeout      |  |
|  911 |  +5246.2 | 0.248    | 29.9s       | 4.40m   | timeout      |  |
|  912 |  +3037.3 | 0.872    | —           | 7.67m   | no_progress  |  |
|  913 |  +3292.9 | 0.937    | —           | 5.55m   | no_progress  |  |
|  914 |  +3531.7 | 1.000    | —           | 7.87m   | crash        |  |
|  915 |  +4158.9 | 0.006    | 39.0s       | 6.08m   | timeout      |  |
|  916 |  +3325.7 | 0.946    | —           | 6.19m   | timeout      |  |
|  917 |  +3239.3 | 0.920    | —           | 5.96m   | no_progress  |  |
|  918 |  +5212.0 | 0.254    | 29.9s       | 4.32m   | timeout      |  |
|  919 |  +3087.6 | 0.844    | —           | 5.26m   | timeout      |  |
|  920 |  +4324.8 | 0.033    | 37.8s       | 5.30m   | timeout      |  |
|  921 |  +4534.8 | 0.069    | 33.2s       | 4.56m   | timeout      |  |
|  922 |  +4664.8 | 0.119    | 34.5s       | 5.25m   | timeout      |  |
|  923 |   +835.4 | 0.229    | —           | 4.67m   | no_progress  |  |
|  924 |  +3111.7 | 0.905    | —           | 5.58m   | no_progress  |  |
|  925 |  +2996.7 | 0.856    | —           | 6.58m   | no_progress  |  |
|  926 |  +4792.6 | 0.117    | 32.2s       | 4.13m   | timeout      |  |
|  927 |  +4712.4 | 0.128    | 33.9s       | 4.97m   | timeout      |  |
|  928 |  +3162.5 | 0.869    | —           | 6.74m   | crash        |  |
|  929 |  +3091.4 | 0.891    | —           | 6.16m   | no_progress  |  |
|  930 |  +2888.6 | 0.811    | —           | 5.98m   | timeout      |  |
|  931 |  +5455.0 | 0.297    | 30.0s       | 3.84m   | timeout      |  |
|  932 |  +4381.7 | 0.043    | 35.9s       | 4.92m   | timeout      |  |
|  933 |  +3207.7 | 0.885    | —           | 6.72m   | timeout      |  |
|  934 |  +1528.0 | 0.408    | —           | 5.13m   | no_progress  |  |
|  935 |  +3163.9 | 0.888    | —           | 6.57m   | timeout      |  |
|  936 |  +4866.6 | 0.164    | 33.7s       | 5.31m   | timeout      |  |
|  937 |  +5320.5 | 0.240    | 26.2s       | 3.74m   | timeout      |  |
|  938 |  +4413.6 | 0.043    | 36.3s       | 4.72m   | timeout      |  |
|  939 |  +3327.3 | 0.933    | —           | 4.73m   | timeout      |  |
|  940 |  +3099.5 | 0.871    | —           | 5.44m   | crash        |  |
|  941 |  +2995.7 | 0.856    | —           | 5.32m   | timeout      |  |
|  942 |  +5037.6 | 0.197    | 31.9s       | 4.15m   | timeout      |  |
|  943 |  +5152.7 | 0.222    | 29.3s       | 6.02m   | timeout      |  |
|  944 |  +2984.7 | 0.847    | —           | 5.83m   | crash        |  |
|  945 |  +5415.7 | 0.297    | 30.2s       | 4.60m   | timeout      |  |
|  946 |  +3019.5 | 0.848    | —           | 6.80m   | crash        |  |
|  947 |  +5809.4 | 0.399    | 26.9s       | 4.94m   | timeout      |  |
|  948 |  +5293.9 | 0.264    | 29.8s       | 5.07m   | timeout      |  |
|  949 |  +4916.5 | 0.169    | 32.0s       | 4.48m   | timeout      |  |
|  950 |  +5468.1 | 0.298    | 30.1s       | 5.27m   | timeout      |  |
|  951 |  +4975.0 | 0.147    | 28.8s       | 6.07m   | timeout      |  |
|  952 |  +4487.4 | 0.067    | 34.3s       | 5.65m   | timeout      |  |
|  953 |  +5227.1 | 0.241    | 30.3s       | 5.17m   | timeout      |  |
|  954 |  +4505.6 | 0.082    | 35.6s       | 3.87m   | timeout      |  |
|  955 |  +3362.3 | 0.941    | —           | 6.02m   | timeout      |  |
|  956 |  +3233.1 | 0.913    | —           | 7.30m   | timeout      |  |
|  957 |  +3015.8 | 0.868    | —           | 3.54m   | crash        |  |
|  958 |  +5666.6 | 0.352    | 28.1s       | 4.58m   | timeout      |  |
|  959 |  +3002.6 | 0.851    | —           | 7.83m   | no_progress  |  |
|  960 |  +5347.3 | 0.239    | 26.8s       | 4.02m   | timeout      |  |
|  961 |  +5360.1 | 0.271    | 29.2s       | 4.88m   | timeout      |  |
|  962 |  +2829.4 | 0.786    | —           | 6.79m   | timeout      |  |
|  963 |  +4546.5 | 0.072    | 33.9s       | 6.06m   | timeout      |  |
|  964 |  +3211.6 | 0.918    | —           | 6.98m   | timeout      |  |
|  965 |  +4569.7 | 0.089    | 35.6s       | 4.53m   | timeout      |  |
|  966 |  +3111.6 | 0.871    | —           | 6.26m   | crash        |  |
|  967 |  +3030.1 | 0.868    | —           | 8.69m   | no_progress  |  |
|  968 |  +3245.2 | 0.922    | —           | 5.80m   | timeout      |  |
|  969 |  +3007.0 | 0.826    | —           | 5.90m   | timeout      |  |
|  970 |  +4896.2 | 0.150    | 31.9s       | 4.03m   | timeout      |  |
|  971 |  +3197.5 | 0.906    | —           | 4.37m   | no_progress  |  |
|  972 |  +2997.0 | 0.854    | —           | 5.61m   | crash        |  |
|  973 |  +3243.5 | 0.905    | —           | 5.64m   | timeout      |  |
|  974 |  +4373.5 | 0.046    | 36.9s       | 6.13m   | timeout      |  |
|  975 |  +3171.4 | 0.923    | —           | 7.46m   | no_progress  |  |
|  976 |  +5023.3 | 0.166    | 29.5s       | 5.14m   | timeout      |  |
|  977 |  +4254.2 | 0.025    | 37.8s       | 4.61m   | timeout      |  |
|  978 |  +3276.2 | 0.935    | —           | 6.61m   | timeout      |  |
|  979 |  +5181.8 | 0.247    | 30.9s       | 4.00m   | timeout      |  |
|  980 |  +4202.5 | 0.017    | 38.6s       | 5.36m   | timeout      |  |
|  981 |  +4404.6 | 0.043    | 36.9s       | 5.41m   | timeout      |  |
|  982 |  +3315.3 | 0.957    | —           | 4.83m   | no_progress  |  |
|  983 |  +3077.7 | 0.872    | —           | 9.22m   | timeout      |  |
|  984 |  +4644.8 | 0.097    | 33.2s       | 4.90m   | timeout      |  |
|  985 |  +4561.9 | 0.070    | 35.4s       | 3.48m   | timeout      |  |
|  986 |  +2917.7 | 0.855    | —           | 5.16m   | no_progress  |  |
|  987 |  +3086.2 | 0.867    | —           | 6.43m   | crash        |  |
|  988 |  +3439.1 | 0.961    | —           | 8.21m   | timeout      |  |
|  989 |  +5391.0 | 0.271    | 30.0s       | 4.32m   | timeout      |  |
|  990 |  +5191.2 | 0.229    | 28.9s       | 5.26m   | timeout      |  |
|  991 |  +3067.0 | 0.863    | —           | 5.96m   | crash        |  |
|  992 |  +4482.0 | 0.069    | 35.9s       | 4.46m   | timeout      |  |
|  993 |  +4506.5 | 0.085    | 35.6s       | 4.63m   | timeout      |  |
|  994 |  +3354.2 | 0.941    | —           | 5.81m   | timeout      |  |
|  995 |  +3080.6 | 0.872    | —           | 6.81m   | timeout      |  |
|  996 |  +4617.3 | 0.089    | 33.7s       | 5.56m   | timeout      |  |
|  997 |  +3304.8 | 0.963    | —           | 9.17m   | timeout      |  |
|  998 |  +5414.6 | 0.264    | 26.7s       | 3.87m   | timeout      |  |
|  999 |  +3187.2 | 0.906    | —           | 7.69m   | timeout      |  |
| 1000 |  +5475.9 | 0.298    | 28.8s       | 5.16m   | timeout      |  |
| 1001 |  +4841.3 | 0.146    | 33.8s       | 4.88m   | timeout      |  |
| 1002 |  +3033.6 | 0.859    | —           | 7.46m   | crash        |  |
| 1003 |  +4228.0 | 0.012    | 39.3s       | 5.32m   | timeout      |  |
| 1004 |  +3314.7 | 0.948    | —           | 4.59m   | no_progress  |  |
| 1005 |  +3110.2 | 0.859    | —           | 5.94m   | timeout      |  |
| 1006 |  +4686.3 | 0.127    | 33.7s       | 4.33m   | timeout      |  |
| 1007 |  +3181.7 | 0.914    | —           | 9.11m   | no_progress  |  |
| 1008 |  +3318.1 | 0.952    | —           | 5.11m   | no_progress  |  |
| 1009 |  +5457.9 | 0.295    | 28.8s       | 3.40m   | timeout      |  |
| 1010 |  +3520.5 | 1.000    | —           | 8.30m   | crash        |  |
| 1011 |  +4367.5 | 0.038    | 37.4s       | 4.77m   | timeout      |  |
| 1012 |  +4407.7 | 0.057    | 36.3s       | 5.42m   | timeout      |  |
| 1013 |  +3043.7 | 0.868    | —           | 4.16m   | crash        |  |
| 1014 |  +5037.7 | 0.203    | 32.5s       | 4.62m   | timeout      |  |
| 1015 |  +3078.6 | 0.882    | —           | 6.11m   | no_progress  |  |
| 1016 |  +2881.3 | 0.819    | —           | 5.48m   | no_progress  |  |

![Greedy rewards](greedy_rewards.png)

![Greedy progress](greedy_progress.png)

![Greedy best run](greedy_best_run.png)

![Weight evolution](greedy_weight_evolution.png)

![Termination reasons](termination_reasons.png)

## Task Metrics (config-independent)

| Metric | Value |
|--------|-------|
| Finish rate | 34.2% (118/345 sims) |
| Best track progress | 1.0000 |
| Mean track progress | 0.5681 |
| Best finish time | 26.2s |
| Mean finish time | 33.4s |
| Mean abs lateral offset | 5.838m |

![Task metrics](task_metrics.png)

![Reward components](reward_components.png)

![Greedy canonical score](greedy_canonical.png)

## Additional Plots

![Greedy action distribution](greedy_action_dist.png)

![Reward trajectory](reward_trajectory.png)

![Policy weight heatmap](policy_weights_heatmap.png)
