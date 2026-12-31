# Experiment: long_cmaes_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2026-12-31 08:34:38
- **End:** 2026-12-31 10:26:23
- **Total runtime:** 1h 51m 45.0s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 51m 43.9s |

## Run Parameters

### Code Version

`0.10.12+g8feb7f2`

### Training

| Parameter | Value |
|-----------|-------|
| track | sc2_MoveToBeacon |
| map_name | MoveToBeacon |
| policy_type | sc2_cmaes |
| obs_spec_preset | minigame |
| n_sims | 625 |
| population_size | 32 |
| initial_sigma | 1.0 |
| eval_episodes | 2 |
| common_episode_seeds | True |
| n_workers | 3 |
| policy_params | {'fn_subset': 'minigame_move', 'population_size': 32, 'initial_sigma': 1.0, 'eval_episodes': 2, '_agent_race': 'terran'} |
| agent_race | terran |
| step_mul | 8 |
| in_game_episode_s | 600.0 |
| screen_size | 64 |
| minimap_size | 64 |
| enable_belief | False |
| self_play | False |
| initial_extreme_random_fraction | 0.0 |
| log_stats_every_n_sims | 50 |

### Reward Config

| Parameter | Value |
|-----------|-------|
| score_weight | 1.0 |
| beacon_distance_weight | 1.0 |
| win_bonus | 0.0 |
| loss_penalty | 0.0 |
| step_penalty | 0.0 |
| economy_weight | 0.0 |
| resource_banking_penalty | 0.0 |
| mineral_banking_threshold | 300.0 |
| gas_banking_threshold | 200.0 |
| idle_worker_penalty | 0.0 |
| new_action_unlock_bonus | 0.0 |
| attack_bonus | 0.0 |
| attack_move_bonus | 0.0 |
| click_attack_bonus | 0.0 |
| attack_friendly_penalty | 0.0 |
| unit_loss_penalty | 0.0 |
| damage_taken_penalty | 0.0 |
| move_exploration_bonus | 0.0 |
| move_repeat_penalty | 0.0 |
| move_self_penalty | 0.0 |
| move_exploration_grid_size | 8 |
| move_exploration_decay_steps | 120 |
| idle_bonus | 0.0 |
| idle_penalty | 0.0 |
| click_attack_cooldown_steps | 8 |
| small_selection_bonus | 0.0 |
| supply_block_penalty | 0.0 |
| supply_growth_bonus | 0.0 |
| worker_growth_bonus | 0.0 |
| army_growth_bonus | 0.0 |
| tech_building_bonus | 0.0 |
| expansion_bonus | 0.0 |
| scout_bonus | 0.0 |
| new_action_usage_bonus | 0.0 |
| build_bonus | 0.0 |
| build_repeat_penalty | 0.0 |
| train_bonus | 0.0 |
| train_repeat_penalty | 0.0 |

## Greedy Phase

Best reward: **+34.8**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  528 |    +30.5 | 15840  | finish       | **NEW BEST** |
|  529 |    +27.0 | 15840  | finish       | **NEW BEST** |
|  530 |    +27.6 | 15840  | finish       | **NEW BEST** |
|  531 |    +30.2 | 15840  | finish       | **NEW BEST** |
|  532 |    +30.8 | 15840  | finish       | **NEW BEST** |
|  533 |    +31.6 | 15840  | finish       |  |
|  534 |    +29.3 | 15840  | finish       | **NEW BEST** |
|  535 |    +31.5 | 15840  | finish       | **NEW BEST** |
|  536 |    +33.9 | 15840  | finish       | **NEW BEST** |
|  537 |    +32.2 | 15840  | finish       | **NEW BEST** |
|  538 |    +27.1 | 15840  | finish       | **NEW BEST** |
|  539 |    +30.4 | 15840  | finish       |  |
|  540 |    +32.4 | 15840  | finish       | **NEW BEST** |
|  541 |    +28.5 | 15840  | finish       | **NEW BEST** |
|  542 |    +30.2 | 15840  | finish       | **NEW BEST** |
|  543 |    +28.7 | 15840  | finish       | **NEW BEST** |
|  544 |    +32.2 | 15840  | finish       | **NEW BEST** |
|  545 |    +31.9 | 15840  | finish       | **NEW BEST** |
|  546 |    +31.3 | 15840  | finish       | **NEW BEST** |
|  547 |    +28.0 | 15840  | finish       | **NEW BEST** |
|  548 |    +29.3 | 15840  | finish       | **NEW BEST** |
|  549 |    +32.5 | 15840  | finish       | **NEW BEST** |
|  550 |    +28.0 | 15840  | finish       |  |
|  551 |    +29.7 | 15840  | finish       | **NEW BEST** |
|  552 |    +27.5 | 15840  | finish       | **NEW BEST** |
|  553 |    +29.9 | 15840  | finish       | **NEW BEST** |
|  554 |    +29.7 | 15840  | finish       | **NEW BEST** |
|  555 |    +28.5 | 15840  | finish       | **NEW BEST** |
|  556 |    +28.9 | 15840  | finish       | **NEW BEST** |
|  557 |    +30.8 | 15840  | finish       | **NEW BEST** |
|  558 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  559 |    +29.7 | 15840  | finish       | **NEW BEST** |
|  560 |    +31.4 | 15840  | finish       | **NEW BEST** |
|  561 |    +27.8 | 15840  | finish       | **NEW BEST** |
|  562 |    +26.2 | 15840  | finish       |  |
|  563 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  564 |    +32.4 | 15840  | finish       | **NEW BEST** |
|  565 |    +32.1 | 15840  | finish       | **NEW BEST** |
|  566 |    +28.6 | 15840  | finish       | **NEW BEST** |
|  567 |    +31.8 | 15840  | finish       | **NEW BEST** |
|  568 |    +31.7 | 15840  | finish       | **NEW BEST** |
|  569 |    +30.7 | 15840  | finish       | **NEW BEST** |
|  570 |    +25.8 | 15840  | finish       | **NEW BEST** |
|  571 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  572 |    +30.6 | 15840  | finish       | **NEW BEST** |
|  573 |    +30.0 | 15840  | finish       | **NEW BEST** |
|  574 |    +29.9 | 15840  | finish       |  |
|  575 |    +32.1 | 15840  | finish       |  |
|  576 |    +28.7 | 15840  | finish       | **NEW BEST** |
|  577 |    +29.1 | 15840  | finish       | **NEW BEST** |
|  578 |    +29.4 | 15840  | finish       | **NEW BEST** |
|  579 |    +27.0 | 15840  | finish       | **NEW BEST** |
|  580 |    +31.3 | 15840  | finish       | **NEW BEST** |
|  581 |    +30.6 | 15840  | finish       | **NEW BEST** |
|  582 |    +26.5 | 15840  | finish       | **NEW BEST** |
|  583 |    +29.4 | 15840  | finish       | **NEW BEST** |
## Task Metrics

| Metric | Value |
|--------|-------|
| Win/Success Rate | 100.0% |


![Greedy rewards](greedy_rewards.png)


![Reward components](reward_components.png)


![Reward component breakdown](reward_component_breakdown.png)


![Action frequency](action_frequency.png)


![Game-state averages](obs_averages.png)


![Spatial target heatmap](spatial_heatmap.png)


![Outcome breakdown](outcome_breakdown.png)


![Skipped frames](skipped_frames.png)


![Time supply-capped](supply_capped.png)


![Resources available over time](resource_series.png)


![Army count over time](army_count.png)


![Reward trajectory](reward_trajectory.png)
