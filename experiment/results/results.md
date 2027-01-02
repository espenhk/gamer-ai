# Experiment: long_cmaes_roaches_per_unit

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 06:24:45
- **End:** 2027-01-02 07:27:24
- **Total runtime:** 1h 02m 39.3s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 02m 38.2s |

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

Best reward: **+106.5**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|   93 |    +69.1 | 31421  | finish       | **NEW BEST** |
|   94 |    +63.4 | 29709  | finish       | **NEW BEST** |
|   95 |    +64.1 | 28843  | finish       | **NEW BEST** |
|   96 |    +75.6 | 32139  | finish       |  |
|   97 |    +74.0 | 31238  | finish       | **NEW BEST** |
|   98 |    +65.4 | 29785  | finish       |  |
|   99 |    +85.4 | 31906  | finish       | **NEW BEST** |
|  100 |    +70.2 | 31252  | finish       | **NEW BEST** |
|  101 |   +106.5 | 40414  | finish       |  |
|  102 |    +55.9 | 26613  | finish       |  |
|  103 |    +57.9 | 28628  | finish       | **NEW BEST** |
|  104 |    +82.9 | 27933  | finish       |  |
|  105 |    +69.8 | 28962  | finish       |  |
|  106 |    +60.4 | 30294  | finish       |  |
|  107 |    +72.1 | 30943  | finish       |  |
|  108 |    +55.9 | 29077  | finish       |  |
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
