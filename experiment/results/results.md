# Experiment: trial_cartpole

**Game:** Gymnasium classic control (CartPole-v1)

## Timings

- **Start:** 2026-12-29 22:04:27
- **End:** 2026-12-29 22:04:28
- **Total runtime:** 1.2s

| Phase | Duration |
|-------|----------|
| Greedy | 0.2s |

## Run Parameters

### Code Version

`0.10.12+g8db1f28`

### Training

| Parameter | Value |
|-----------|-------|
| track | CartPole-v1 |
| map_name | CartPole-v1 |
| speed | 1.0 |
| use_env_episode_length | True |
| in_game_episode_s | 10.0 |
| n_sims | 200 |
| policy_type | genetic |
| patience | 0 |
| policy_params | {} |

### Reward Config

| Parameter | Value |
|-----------|-------|
| native_reward_scale | 1.0 |
| step_penalty | 0.0 |
| finish_bonus | 0.0 |
| crash_penalty | 0.0 |

## Greedy Phase

Best reward: **+500.0**

| Sim  | Reward   | Progress | Finish Time | Mean abs lat | Reason       | Result       |
|------|----------|----------|-------------|--------------|--------------|-------------|
|   13 |   +500.0 | 0.000    | —           | —       | timeout      |  |
|   14 |   +500.0 | 0.000    | —           | —       | timeout      |  |

![Greedy rewards](greedy_rewards.png)

## Reward Moving Average

Mean reward over the last 2 episode(s): **+500.0**

Solved threshold: 475 → **solved**

_The solved check compares against Gymnasium's published `reward_threshold` and is only meaningful with the default `reward_config.yaml` (no shaping)._

![Reward moving average](reward_moving_average.png)

## Gym Classic Metrics

| Metric | Value |
|--------|-------|
| Best episode return | +500.0 |
| Mean episode return | +500.0 |
| Mean steps per simulation | 4096.0 |
| Outcomes (one episode per simulation) | timeout: 2 |

## Additional Plots

![Episode return](gym_classic_episode_returns.png)

![Episode length](gym_classic_episode_lengths.png)

![Episode outcomes](gym_classic_termination_outcomes.png)

![Action histogram](gym_classic_action_histogram.png)

![Reward trajectory](reward_trajectory.png)
