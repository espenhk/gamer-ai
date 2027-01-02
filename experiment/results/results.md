# Experiment: long_cmaes_roaches_per_unit

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 04:31:25
- **End:** 2027-01-02 06:24:26
- **Total runtime:** 1h 53m 00.5s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 52m 59.4s |

## Run Parameters

### Code Version

`0.10.12+ga8347de`

### Training

| Parameter | Value |
|-----------|-------|
| track | sc2_DefeatRoaches |
| map_name | DefeatRoaches |
| policy_type | sc2_cmaes |
| obs_spec_preset | per_unit |
| n_sims | 400 |
| population_size | 32 |
| initial_sigma | 0.3 |
| eval_episodes | 8 |
| common_episode_seeds | True |
| champion_confirm_episodes | 20 |
| n_workers | 3 |
| policy_params | {'initial_weights': 'focus', 'population_size': 32, 'initial_sigma': 0.3, 'eval_episodes': 8, '_agent_race': 'terran'} |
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

Best reward: **+103.0**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|   63 |    +67.2 | 31892  | finish       | **NEW BEST** |
|   64 |    +56.0 | 29755  | finish       |  |
|   65 |    +79.5 | 32294  | finish       |  |
|   66 |    +56.4 | 29104  | finish       |  |
|   67 |    +66.0 | 24841  | finish       |  |
|   68 |    +60.4 | 31068  | finish       | **NEW BEST** |
|   69 |    +63.5 | 28930  | finish       |  |
|   70 |    +59.0 | 24401  | finish       |  |
|   71 |    +56.5 | 28000  | finish       |  |
|   72 |    +60.4 | 29630  | finish       |  |
|   73 |    +60.2 | 29201  | finish       |  |
|   74 |   +103.0 | 35523  | finish       |  |
|   75 |    +57.9 | 29311  | finish       | **NEW BEST** |
|   76 |    +54.6 | 30402  | finish       | **NEW BEST** |
|   77 |    +61.5 | 33501  | finish       | **NEW BEST** |
|   78 |    +57.1 | 30431  | finish       | **NEW BEST** |
|   79 |    +72.4 | 30372  | finish       |  |
|   80 |    +59.8 | 29184  | finish       |  |
|   81 |    +63.4 | 31642  | finish       | **NEW BEST** |
|   82 |    +77.2 | 34589  | finish       |  |
|   83 |    +51.5 | 24276  | finish       |  |
|   84 |    +77.2 | 34051  | finish       |  |
|   85 |    +63.4 | 29050  | finish       |  |
|   86 |    +69.1 | 30728  | finish       | **NEW BEST** |
|   87 |    +51.5 | 27748  | finish       | **NEW BEST** |
|   88 |    +60.4 | 29690  | finish       |  |
|   89 |    +54.6 | 27757  | finish       |  |
|   90 |   +101.8 | 35214  | finish       | **NEW BEST** |
|   91 |    +59.0 | 29324  | finish       | **NEW BEST** |
|   92 |    +55.2 | 29133  | finish       | **NEW BEST** |
## Task Metrics

| Metric | Value |
|--------|-------|
| Win/Success Rate | 100.0% |


![Greedy rewards](greedy_rewards.png)


![Reward components](reward_components.png)


![Reward component breakdown](reward_component_breakdown.png)


![Action frequency](action_frequency.png)


![Game-state averages](obs_averages.png)


![Outcome breakdown](outcome_breakdown.png)


![Skipped frames](skipped_frames.png)


![Time supply-capped](supply_capped.png)


![Resources available over time](resource_series.png)


![Army count over time](army_count.png)


![Build order](build_order.png)


![Reward trajectory](reward_trajectory.png)
