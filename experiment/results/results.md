# Experiment: long_cmaes_dzb_spread

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-01 18:16:32
- **End:** 2027-01-01 20:07:54
- **Total runtime:** 1h 51m 21.9s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 51m 20.8s |

## Run Parameters

### Code Version

`0.10.12+g4f53334`

### Training

| Parameter | Value |
|-----------|-------|
| track | sc2_DefeatZerglingsAndBanelings |
| map_name | DefeatZerglingsAndBanelings |
| policy_type | sc2_cmaes |
| obs_spec_preset | move_attack_spread |
| n_sims | 400 |
| population_size | 24 |
| initial_sigma | 0.3 |
| eval_episodes | 4 |
| common_episode_seeds | True |
| champion_confirm_episodes | 20 |
| n_workers | 3 |
| policy_params | {'fn_subset': 'minigame_spread', 'initial_fn_bias': {'spread_line': 4.0, 'attack_target_0': 2.0}, 'population_size': 24, 'initial_sigma': 0.3, 'eval_episodes': 4, '_agent_race': 'terran'} |
| agent_race | terran |
| step_mul | 8 |
| in_game_episode_s | 600.0 |
| screen_size | 64 |
| minimap_size | 64 |
| enable_belief | False |
| self_play | False |
| initial_extreme_random_fraction | 0.0 |
| log_stats_every_n_sims | 1 |

### Reward Config

| Parameter | Value |
|-----------|-------|
| score_weight | 1.0 |
| beacon_distance_weight | 0.0 |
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

Best reward: **+182.8**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|   76 |   +146.2 | 17286  | finish       | **NEW BEST** |
|   77 |   +125.8 | 16490  | finish       |  |
|   78 |   +182.0 | 21463  | finish       |  |
|   79 |   +100.2 | 15887  | finish       |  |
|   80 |   +110.5 | 16207  | finish       |  |
|   81 |   +141.2 | 17343  | finish       |  |
|   82 |   +129.0 | 17344  | finish       | **NEW BEST** |
|   83 |   +136.0 | 13436  | finish       |  |
|   84 |   +160.0 | 16566  | finish       | **NEW BEST** |
|   85 |   +151.2 | 18879  | finish       | **NEW BEST** |
|   86 |   +135.0 | 17040  | finish       |  |
|   87 |   +182.8 | 18246  | finish       |  |
|   88 |   +146.2 | 15661  | finish       |  |
|   89 |   +149.8 | 13171  | finish       |  |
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


![Build order](build_order.png)


![Reward trajectory](reward_trajectory.png)
