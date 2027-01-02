# Experiment: long_cmaes_dzb_per_unit

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 09:41:41
- **End:** 2027-01-02 11:35:31
- **Total runtime:** 1h 53m 49.6s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 53m 48.5s |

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

Best reward: **+633.0**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  134 |   +623.0 | 31339  | finish       |  |
|  135 |   +602.8 | 28837  | finish       |  |
|  136 |   +617.0 | 30723  | finish       |  |
|  137 |   +604.0 | 31018  | finish       |  |
|  138 |   +611.2 | 32832  | finish       | **NEW BEST** |
|  139 |   +605.2 | 30751  | finish       |  |
|  140 |   +608.0 | 32642  | finish       |  |
|  141 |   +604.5 | 33075  | finish       |  |
|  142 |   +589.0 | 22019  | finish       |  |
|  143 |   +604.8 | 31863  | finish       | **NEW BEST** |
|  144 |   +593.0 | 32369  | finish       | **NEW BEST** |
|  145 |   +592.8 | 22342  | finish       |  |
|  146 |   +600.8 | 32725  | finish       |  |
|  147 |   +624.0 | 32635  | finish       |  |
|  148 |   +627.8 | 32214  | finish       |  |
|  149 |   +633.0 | 22437  | finish       |  |
|  150 |   +628.8 | 31153  | finish       |  |
|  151 |   +619.8 | 31786  | finish       |  |
|  152 |   +607.8 | 31657  | finish       | **NEW BEST** |
|  153 |   +604.5 | 32553  | finish       |  |
|  154 |   +632.2 | 33463  | finish       | **NEW BEST** |
|  155 |   +619.8 | 31532  | finish       |  |
|  156 |   +629.2 | 30810  | finish       | **NEW BEST** |
|  157 |   +629.5 | 30023  | finish       | **NEW BEST** |
|  158 |   +626.8 | 30355  | finish       |  |
|  159 |   +606.8 | 30456  | finish       |  |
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
