# Experiment: long_cmaes_mtb

**Game:** StarCraft 2

## Timings

- **Start:** 2027-01-02 05:21:55
- **End:** 2027-01-02 07:12:00
- **Total runtime:** 1h 50m 04.7s

| Phase | Duration |
|-------|----------|
| Greedy | 1h 50m 03.7s |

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

Best reward: **+38.5**

| Sim  | Reward   | Steps  | Reason       | Result       |
|------|----------|--------|--------------|-------------|
|  399 |    +34.2 | 15840  | finish       |  |
|  400 |    +35.5 | 15840  | finish       |  |
|  401 |    +35.1 | 15840  | finish       |  |
|  402 |    +35.1 | 15840  | finish       |  |
|  403 |    +34.7 | 15840  | finish       |  |
|  404 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  405 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  406 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  407 |    +36.0 | 15840  | finish       |  |
|  408 |    +35.2 | 15840  | finish       |  |
|  409 |    +37.5 | 15840  | finish       | **NEW BEST** |
|  410 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  411 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  412 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  413 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  414 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  415 |    +35.1 | 15840  | finish       |  |
|  416 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  417 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  418 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  419 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  420 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  421 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  422 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  423 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  424 |    +37.9 | 15840  | finish       |  |
|  425 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  426 |    +34.1 | 15840  | finish       | **NEW BEST** |
|  427 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  428 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  429 |    +33.3 | 15840  | finish       | **NEW BEST** |
|  430 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  431 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  432 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  433 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  434 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  435 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  436 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  437 |    +35.3 | 15840  | finish       | **NEW BEST** |
|  438 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  439 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  440 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  441 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  442 |    +33.7 | 15840  | finish       | **NEW BEST** |
|  443 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  444 |    +37.5 | 15840  | finish       | **NEW BEST** |
|  445 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  446 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  447 |    +35.2 | 15840  | finish       |  |
|  448 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  449 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  450 |    +33.7 | 15840  | finish       |  |
|  451 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  452 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  453 |    +35.6 | 15840  | finish       |  |
|  454 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  455 |    +33.7 | 15840  | finish       |  |
|  456 |    +35.6 | 15840  | finish       |  |
|  457 |    +34.5 | 15840  | finish       | **NEW BEST** |
|  458 |    +33.2 | 15840  | finish       |  |
|  459 |    +36.4 | 15840  | finish       | **NEW BEST** |
|  460 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  461 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  462 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  463 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  464 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  465 |    +32.4 | 15840  | finish       | **NEW BEST** |
|  466 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  467 |    +34.1 | 15840  | finish       |  |
|  468 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  469 |    +36.9 | 15840  | finish       | **NEW BEST** |
|  470 |    +35.0 | 15840  | finish       | **NEW BEST** |
|  471 |    +36.9 | 15840  | finish       | **NEW BEST** |
|  472 |    +37.4 | 15840  | finish       | **NEW BEST** |
|  473 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  474 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  475 |    +35.5 | 15840  | finish       | **NEW BEST** |
|  476 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  477 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  478 |    +33.1 | 15840  | finish       | **NEW BEST** |
|  479 |    +32.8 | 15840  | finish       |  |
|  480 |    +32.7 | 15840  | finish       | **NEW BEST** |
|  481 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  482 |    +34.6 | 15840  | finish       |  |
|  483 |    +33.7 | 15840  | finish       |  |
|  484 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  485 |    +33.2 | 15840  | finish       |  |
|  486 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  487 |    +35.2 | 15840  | finish       |  |
|  488 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  489 |    +33.6 | 15840  | finish       | **NEW BEST** |
|  490 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  491 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  492 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  493 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  494 |    +37.0 | 15840  | finish       | **NEW BEST** |
|  495 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  496 |    +32.4 | 15840  | finish       | **NEW BEST** |
|  497 |    +36.7 | 15840  | finish       | **NEW BEST** |
|  498 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  499 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  500 |    +37.0 | 15840  | finish       | **NEW BEST** |
|  501 |    +36.2 | 15840  | finish       | **NEW BEST** |
|  502 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  503 |    +38.5 | 15840  | finish       | **NEW BEST** |
|  504 |    +32.8 | 15840  | finish       |  |
|  505 |    +36.0 | 15840  | finish       |  |
|  506 |    +34.7 | 15840  | finish       |  |
|  507 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  508 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  509 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  510 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  511 |    +36.5 | 15840  | finish       | **NEW BEST** |
|  512 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  513 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  514 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  515 |    +35.8 | 15840  | finish       |  |
|  516 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  517 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  518 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  519 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  520 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  521 |    +36.7 | 15840  | finish       | **NEW BEST** |
|  522 |    +36.7 | 15840  | finish       | **NEW BEST** |
|  523 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  524 |    +35.6 | 15840  | finish       |  |
|  525 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  526 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  527 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  528 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  529 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  530 |    +34.9 | 15840  | finish       | **NEW BEST** |
|  531 |    +35.9 | 15840  | finish       | **NEW BEST** |
|  532 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  533 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  534 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  535 |    +34.2 | 15840  | finish       | **NEW BEST** |
|  536 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  537 |    +38.0 | 15840  | finish       | **NEW BEST** |
|  538 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  539 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  540 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  541 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  542 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  543 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  544 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  545 |    +34.8 | 15840  | finish       | **NEW BEST** |
|  546 |    +36.0 | 15840  | finish       | **NEW BEST** |
|  547 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  548 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  549 |    +34.7 | 15840  | finish       |  |
|  550 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  551 |    +35.6 | 15840  | finish       |  |
|  552 |    +32.8 | 15840  | finish       | **NEW BEST** |
|  553 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  554 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  555 |    +34.6 | 15840  | finish       | **NEW BEST** |
|  556 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  557 |    +36.4 | 15840  | finish       | **NEW BEST** |
|  558 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  559 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  560 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  561 |    +33.8 | 15840  | finish       | **NEW BEST** |
|  562 |    +38.1 | 15840  | finish       | **NEW BEST** |
|  563 |    +38.1 | 15840  | finish       | **NEW BEST** |
|  564 |    +36.2 | 15840  | finish       | **NEW BEST** |
|  565 |    +36.6 | 15840  | finish       | **NEW BEST** |
|  566 |    +34.6 | 15840  | finish       |  |
|  567 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  568 |    +35.7 | 15840  | finish       |  |
|  569 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  570 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  571 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  572 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  573 |    +37.1 | 15840  | finish       | **NEW BEST** |
|  574 |    +34.7 | 15840  | finish       |  |
|  575 |    +38.0 | 15840  | finish       |  |
|  576 |    +34.7 | 15840  | finish       |  |
|  577 |    +32.9 | 15840  | finish       | **NEW BEST** |
|  578 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  579 |    +37.0 | 15840  | finish       | **NEW BEST** |
|  580 |    +36.3 | 15840  | finish       | **NEW BEST** |
|  581 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  582 |    +33.2 | 15840  | finish       | **NEW BEST** |
|  583 |    +33.6 | 15840  | finish       | **NEW BEST** |
|  584 |    +35.1 | 15840  | finish       |  |
|  585 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  586 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  587 |    +32.9 | 15840  | finish       | **NEW BEST** |
|  588 |    +35.1 | 15840  | finish       | **NEW BEST** |
|  589 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  590 |    +34.7 | 15840  | finish       | **NEW BEST** |
|  591 |    +36.1 | 15840  | finish       | **NEW BEST** |
|  592 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  593 |    +34.3 | 15840  | finish       | **NEW BEST** |
|  594 |    +35.3 | 15840  | finish       | **NEW BEST** |
|  595 |    +33.7 | 15840  | finish       | **NEW BEST** |
|  596 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  597 |    +35.2 | 15840  | finish       | **NEW BEST** |
|  598 |    +35.6 | 15840  | finish       | **NEW BEST** |
|  599 |    +35.7 | 15840  | finish       | **NEW BEST** |
|  600 |    +34.3 | 15840  | finish       | **NEW BEST** |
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
