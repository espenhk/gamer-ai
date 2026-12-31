# Experiment: long_cmaes_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2026-12-31 10:27:08
- **End:** 2026-12-31 11:51:54
- **Total runtime:** 1h 24m 46.0s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 24m 44.9s |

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

Best reward: **+33.5**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  584 |    +29.1 | 15840  | finish       | **NEW BEST** |
|  585 |    +30.3 | 15840  | finish       | **NEW BEST** |
|  586 |    +30.4 | 15840  | finish       | **NEW BEST** |
|  587 |    +26.5 | 15840  | finish       | **NEW BEST** |
|  588 |    +29.1 | 15840  | finish       | **NEW BEST** |
|  589 |    +32.9 | 15840  | finish       | **NEW BEST** |
|  590 |    +31.6 | 15840  | finish       | **NEW BEST** |
|  591 |    +33.5 | 15840  | finish       | **NEW BEST** |
|  592 |    +30.8 | 15840  | finish       | **NEW BEST** |
|  593 |    +32.1 | 15840  | finish       | **NEW BEST** |
|  594 |    +29.9 | 15840  | finish       | **NEW BEST** |
|  595 |    +30.5 | 15840  | finish       | **NEW BEST** |
|  596 |    +31.0 | 15840  | finish       | **NEW BEST** |
|  597 |    +29.9 | 15840  | finish       | **NEW BEST** |
|  598 |    +30.8 | 15840  | finish       | **NEW BEST** |
|  599 |    +29.6 | 15840  | finish       | **NEW BEST** |
|  600 |    +28.9 | 15840  | finish       | **NEW BEST** |
|  601 |    +33.0 | 15840  | finish       | **NEW BEST** |
|  602 |    +30.3 | 15840  | finish       | **NEW BEST** |
|  603 |    +32.1 | 15840  | finish       | **NEW BEST** |
|  604 |    +32.6 | 15840  | finish       | **NEW BEST** |
|  605 |    +31.8 | 15840  | finish       | **NEW BEST** |
|  606 |    +32.1 | 15840  | finish       | **NEW BEST** |
|  607 |    +33.1 | 15840  | finish       | **NEW BEST** |
|  608 |    +32.6 | 15840  | finish       | **NEW BEST** |
|  609 |    +32.5 | 15840  | finish       | **NEW BEST** |
|  610 |    +27.6 | 15840  | finish       | **NEW BEST** |
|  611 |    +30.1 | 15840  | finish       | **NEW BEST** |
|  612 |    +31.8 | 15840  | finish       | **NEW BEST** |
|  613 |    +31.5 | 15840  | finish       | **NEW BEST** |
|  614 |    +33.4 | 15840  | finish       | **NEW BEST** |
|  615 |    +32.1 | 15840  | finish       | **NEW BEST** |
|  616 |    +28.6 | 15840  | finish       | **NEW BEST** |
|  617 |    +30.3 | 15840  | finish       | **NEW BEST** |
|  618 |    +27.6 | 15840  | finish       | **NEW BEST** |
|  619 |    +32.6 | 15840  | finish       | **NEW BEST** |
|  620 |    +26.6 | 15840  | finish       | **NEW BEST** |
|  621 |    +33.4 | 15840  | finish       | **NEW BEST** |
|  622 |    +27.3 | 15840  | finish       | **NEW BEST** |
|  623 |    +31.4 | 15840  | finish       | **NEW BEST** |
|  624 |    +25.4 | 15840  | finish       | **NEW BEST** |
|  625 |    +32.2 | 15840  | finish       | **NEW BEST** |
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
