# Experiment: long_cmaes_dzb_per_unit

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 11:36:13
- **End:** 2027-01-02 13:29:04
- **Total runtime:** 1h 52m 50.6s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 52m 49.5s |

## Run Parameters

### Code Version

`0.10.12+ga8347de`

### Training

| Parameter | Value |
|-----------|-------|
| track | sc2_DefeatZerglingsAndBanelings |
| map_name | DefeatZerglingsAndBanelings |
| policy_type | sc2_cmaes |
| obs_spec_preset | per_unit |
| n_sims | 350 |
| population_size | 24 |
| initial_sigma | 0.3 |
| eval_episodes | 4 |
| common_episode_seeds | True |
| champion_confirm_episodes | 20 |
| n_workers | 3 |
| policy_params | {'initial_weights': 'spread_focus', 'population_size': 24, 'initial_sigma': 0.3, 'eval_episodes': 4, '_agent_race': 'terran'} |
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

Best reward: **+642.8**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  160 |   +615.2 | 31554  | finish       | **NEW BEST** |
|  161 |   +623.0 | 29671  | finish       | **NEW BEST** |
|  162 |   +598.0 | 22121  | finish       |  |
|  163 |   +603.2 | 31533  | finish       | **NEW BEST** |
|  164 |   +614.0 | 31439  | finish       |  |
|  165 |   +615.5 | 31142  | finish       | **NEW BEST** |
|  166 |   +602.2 | 30707  | finish       |  |
|  167 |   +605.2 | 30747  | finish       | **NEW BEST** |
|  168 |   +622.0 | 30670  | finish       |  |
|  169 |   +642.8 | 30501  | finish       |  |
|  170 |   +632.2 | 31779  | finish       |  |
|  171 |   +608.0 | 30400  | finish       | **NEW BEST** |
|  172 |   +598.5 | 31105  | finish       | **NEW BEST** |
|  173 |   +608.8 | 32062  | finish       | **NEW BEST** |
|  174 |   +632.2 | 31411  | finish       |  |
|  175 |   +617.0 | 31634  | finish       | **NEW BEST** |
|  176 |   +633.0 | 30860  | finish       |  |
|  177 |   +605.2 | 31684  | finish       | **NEW BEST** |
|  178 |   +597.8 | 29810  | finish       |  |
|  179 |   +613.0 | 31810  | finish       | **NEW BEST** |
|  180 |   +619.2 | 32545  | finish       |  |
|  181 |   +630.8 | 31395  | finish       |  |
|  182 |   +632.8 | 29991  | finish       |  |
|  183 |   +632.2 | 32143  | finish       |  |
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
