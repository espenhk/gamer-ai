# Experiment: long_cmaes_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 03:31:10
- **End:** 2027-01-02 05:21:30
- **Total runtime:** 1h 50m 20.9s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 50m 19.9s |

## Run Parameters

### Code Version

`0.10.12+gb0ea8f2`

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
| n_workers | 4 |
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

Best reward: **+37.7**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  195 |    +16.3 | 15840  | finish       | **NEW BEST** |
|  196 |    +12.4 | 15840  | finish       |  |
|  197 |    +33.9 | 15840  | finish       | **NEW BEST** |
|  198 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  199 |    +32.9 | 15840  | finish       |  |
|  200 |    +17.3 | 15840  | finish       |  |
|  201 |    +11.3 | 15840  | finish       |  |
|  202 |    +18.6 | 15840  | finish       |  |
|  203 |    +26.0 | 15840  | finish       | **NEW BEST** |
|  204 |    +34.4 | 15840  | finish       |  |
|  205 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  206 |    +18.0 | 15840  | finish       |  |
|  207 |     +8.9 | 15840  | finish       |  |
|  208 |    +28.1 | 15840  | finish       |  |
|  209 |    +18.7 | 15840  | finish       |  |
|  210 |    +33.0 | 15840  | finish       |  |
|  211 |    +34.2 | 15840  | finish       |  |
|  212 |     +9.9 | 15840  | finish       |  |
|  213 |    +19.7 | 15840  | finish       |  |
|  214 |    +33.0 | 15840  | finish       |  |
|  215 |    +23.0 | 15840  | finish       |  |
|  216 |    +27.9 | 15840  | finish       |  |
|  217 |    +31.6 | 15840  | finish       |  |
|  218 |    +17.7 | 15840  | finish       |  |
|  219 |    +30.5 | 15840  | finish       |  |
|  220 |    +34.5 | 15840  | finish       |  |
|  221 |    +27.9 | 15840  | finish       |  |
|  222 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  223 |    +22.3 | 15840  | finish       |  |
|  224 |    +30.9 | 15840  | finish       | **NEW BEST** |
|  225 |    +32.6 | 15840  | finish       | **NEW BEST** |
|  226 |    +33.1 | 15840  | finish       | **NEW BEST** |
|  227 |    +30.4 | 15840  | finish       | **NEW BEST** |
|  228 |    +22.8 | 15840  | finish       | **NEW BEST** |
|  229 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  230 |    +31.9 | 15840  | finish       | **NEW BEST** |
|  231 |    +33.9 | 15840  | finish       | **NEW BEST** |
|  232 |    +33.9 | 15840  | finish       | **NEW BEST** |
|  233 |    +31.9 | 15840  | finish       |  |
|  234 |    +31.4 | 15840  | finish       | **NEW BEST** |
|  235 |    +31.7 | 15840  | finish       | **NEW BEST** |
|  236 |    +37.0 | 15840  | finish       | **NEW BEST** |
|  237 |    +35.6 | 15840  | finish       |  |
|  238 |    +34.0 | 15840  | finish       |  |
|  239 |    +17.0 | 15840  | finish       |  |
|  240 |    +33.8 | 15840  | finish       |  |
|  241 |    +34.8 | 15840  | finish       |  |
|  242 |    +35.5 | 15840  | finish       |  |
|  243 |    +23.6 | 15840  | finish       |  |
|  244 |    +33.6 | 15840  | finish       |  |
|  245 |    +34.6 | 15840  | finish       |  |
|  246 |    +35.3 | 15840  | finish       |  |
|  247 |    +33.2 | 15840  | finish       |  |
|  248 |    +34.0 | 15840  | finish       |  |
|  249 |    +32.7 | 15840  | finish       |  |
|  250 |    +33.9 | 15840  | finish       |  |
|  251 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  252 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  253 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  254 |    +33.1 | 15840  | finish       |  |
|  255 |    +36.7 | 15840  | finish       |  |
|  256 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  257 |    +36.0 | 15840  | finish       |  |
|  258 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  259 |    +33.9 | 15840  | finish       |  |
|  260 |    +34.1 | 15840  | finish       |  |
|  261 |    +33.0 | 15840  | finish       | **NEW BEST** |
|  262 |    +34.5 | 15840  | finish       | **NEW BEST** |
|  263 |    +30.1 | 15840  | finish       |  |
|  264 |    +35.5 | 15840  | finish       |  |
|  265 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  266 |    +32.9 | 15840  | finish       | **NEW BEST** |
|  267 |    +33.5 | 15840  | finish       |  |
|  268 |    +31.9 | 15840  | finish       |  |
|  269 |    +10.2 | 15840  | finish       |  |
|  270 |    +35.0 | 15840  | finish       |  |
|  271 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  272 |    +28.6 | 15840  | finish       |  |
|  273 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  274 |    +36.9 | 15840  | finish       | **NEW BEST** |
|  275 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  276 |    +32.4 | 15840  | finish       |  |
|  277 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  278 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  279 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  280 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  281 |    +35.0 | 15840  | finish       | **NEW BEST** |
|  282 |    +35.3 | 15840  | finish       |  |
|  283 |    +35.0 | 15840  | finish       |  |
|  284 |    +32.1 | 15840  | finish       |  |
|  285 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  286 |    +32.3 | 15840  | finish       | **NEW BEST** |
|  287 |    +34.0 | 15840  | finish       | **NEW BEST** |
|  288 |    +35.0 | 15840  | finish       | **NEW BEST** |
|  289 |    +33.7 | 15840  | finish       | **NEW BEST** |
|  290 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  291 |    +35.6 | 15840  | finish       |  |
|  292 |    +34.9 | 15840  | finish       | **NEW BEST** |
|  293 |    +34.9 | 15840  | finish       |  |
|  294 |    +35.3 | 15840  | finish       | **NEW BEST** |
|  295 |    +33.4 | 15840  | finish       |  |
|  296 |    +33.4 | 15840  | finish       | **NEW BEST** |
|  297 |    +34.7 | 15840  | finish       |  |
|  298 |    +33.1 | 15840  | finish       |  |
|  299 |    +34.4 | 15840  | finish       |  |
|  300 |    +32.5 | 15840  | finish       |  |
|  301 |    +37.7 | 15840  | finish       | **NEW BEST** |
|  302 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  303 |    +33.5 | 15840  | finish       | **NEW BEST** |
|  304 |    +33.4 | 15840  | finish       | **NEW BEST** |
|  305 |    +34.1 | 15840  | finish       |  |
|  306 |    +34.9 | 15840  | finish       |  |
|  307 |    +34.1 | 15840  | finish       |  |
|  308 |    +33.5 | 15840  | finish       | **NEW BEST** |
|  309 |    +36.4 | 15840  | finish       | **NEW BEST** |
|  310 |    +35.3 | 15840  | finish       | **NEW BEST** |
|  311 |    +34.9 | 15840  | finish       | **NEW BEST** |
|  312 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  313 |    +34.1 | 15840  | finish       | **NEW BEST** |
|  314 |    +33.5 | 15840  | finish       |  |
|  315 |    +36.9 | 15840  | finish       |  |
|  316 |    +33.5 | 15840  | finish       |  |
|  317 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  318 |    +35.8 | 15840  | finish       | **NEW BEST** |
|  319 |    +35.4 | 15840  | finish       | **NEW BEST** |
|  320 |    +34.5 | 15840  | finish       | **NEW BEST** |
|  321 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  322 |    +32.6 | 15840  | finish       | **NEW BEST** |
|  323 |    +35.3 | 15840  | finish       | **NEW BEST** |
|  324 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  325 |    +35.4 | 15840  | finish       | **NEW BEST** |
|  326 |    +35.4 | 15840  | finish       | **NEW BEST** |
|  327 |    +33.5 | 15840  | finish       |  |
|  328 |    +32.4 | 15840  | finish       | **NEW BEST** |
|  329 |    +33.8 | 15840  | finish       |  |
|  330 |    +31.7 | 15840  | finish       |  |
|  331 |    +35.2 | 15840  | finish       |  |
|  332 |    +31.9 | 15840  | finish       |  |
|  333 |    +34.4 | 15840  | finish       |  |
|  334 |    +33.5 | 15840  | finish       | **NEW BEST** |
|  335 |    +33.1 | 15840  | finish       | **NEW BEST** |
|  336 |    +36.3 | 15840  | finish       | **NEW BEST** |
|  337 |    +34.1 | 15840  | finish       | **NEW BEST** |
|  338 |    +32.9 | 15840  | finish       |  |
|  339 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  340 |    +36.4 | 15840  | finish       | **NEW BEST** |
|  341 |    +34.5 | 15840  | finish       | **NEW BEST** |
|  342 |    +32.2 | 15840  | finish       | **NEW BEST** |
|  343 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  344 |    +33.0 | 15840  | finish       | **NEW BEST** |
|  345 |    +34.5 | 15840  | finish       | **NEW BEST** |
|  346 |    +36.0 | 15840  | finish       |  |
|  347 |    +34.4 | 15840  | finish       | **NEW BEST** |
|  348 |    +36.9 | 15840  | finish       | **NEW BEST** |
|  349 |    +35.9 | 15840  | finish       | **NEW BEST** |
|  350 |    +37.0 | 15840  | finish       |  |
|  351 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  352 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  353 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  354 |    +36.8 | 15840  | finish       | **NEW BEST** |
|  355 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  356 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  357 |    +33.6 | 15840  | finish       | **NEW BEST** |
|  358 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  359 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  360 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  361 |    +35.9 | 15840  | finish       |  |
|  362 |    +32.2 | 15840  | finish       | **NEW BEST** |
|  363 |    +34.1 | 15840  | finish       |  |
|  364 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  365 |    +35.4 | 15840  | finish       | **NEW BEST** |
|  366 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  367 |    +34.1 | 15840  | finish       | **NEW BEST** |
|  368 |    +33.0 | 15840  | finish       | **NEW BEST** |
|  369 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  370 |    +32.6 | 15840  | finish       |  |
|  371 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  372 |    +33.7 | 15840  | finish       | **NEW BEST** |
|  373 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  374 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  375 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  376 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  377 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  378 |    +35.4 | 15840  | finish       |  |
|  379 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  380 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  381 |    +34.9 | 15840  | finish       |  |
|  382 |    +36.0 | 15840  | finish       |  |
|  383 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  384 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  385 |    +34.2 | 15840  | finish       |  |
|  386 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  387 |    +33.7 | 15840  | finish       |  |
|  388 |    +34.6 | 15840  | finish       |  |
|  389 |    +35.0 | 15840  | finish       |  |
|  390 |    +37.5 | 15840  | finish       | **NEW BEST** |
|  391 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  392 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  393 |    +37.1 | 15840  | finish       |  |
|  394 |    +34.1 | 15840  | finish       | **NEW BEST** |
|  395 |    +37.0 | 15840  | finish       | **NEW BEST** |
|  396 |    +36.0 | 15840  | finish       |  |
|  397 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  398 |    +37.5 | 15840  | finish       | **NEW BEST** |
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
