# CarRacing

Gymnasium `CarRacing-v3` integration for the tmnf-ai reinforcement learning framework. No separate game binary is needed — the environment runs entirely inside Python.

- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Python dependencies](#python-dependencies)
- [Running](#running)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Termination](#termination)
- [Example commands](#example-commands)
  - [Single experiment](#single-experiment)
  - [Grid search](#grid-search)
- [Supported policies](#supported-policies)

---

## Installation

### Prerequisites

- Python 3.11+, Poetry

### Python dependencies

```bash
poetry install --with car_racing
```

This pulls in the `car_racing` optional group (`gymnasium[box2d]` — `box2d`,
`swig`, and `pygame`). Add `deep_rl` too if you want the SAC/PPO/etc.
policies (`poetry install --with car_racing,deep_rl`).

---

## Running

No external process is required. Gymnasium manages the environment lifecycle internally. Just run the training command and everything starts automatically.

---

## Configuration

| File | Purpose |
|---|---|
| `games/car_racing/config/training_params.yaml` | Episode settings, policy type, hyperparams |
| `games/car_racing/config/reward_config.yaml` | Reward weights |

### Skipping the unused image (`skip_state_render`)

`CarRacing-v3` draws its 96×96 pixel observation on every step, even with
`render_mode=None`. This integration uses a vector observation and discards
the image, and drawing it is almost the whole cost of a step.

| Training param | Default | Description |
|---|---|---|
| `skip_state_render` | `true` | Do not draw the image. `false` draws it on every step, as Gymnasium does. |

The default is on because the results are identical: the image is only returned
by `CarRacing.step`, never read by the physics, reward or termination, and
`tests/test_car_racing_render_skip.py` steps both variants side by side over
full episodes (completed laps, off-track crash, playfield exit, timeout) with
exact equality.

- `render_mode="human"` / `"rgb_array"` drawing is not affected, and an env with
  any `render_mode` set draws the observation too.
- Code that reads pixels from the wrapped env must construct `CarRacingEnv` (or
  call `make_env`) with `skip_state_render=False`; otherwise the image is all zeros.
  `CarRacingEnv.renders_observation_image` says which it is: check it before using
  the image.
- The env does not skip, whatever the setting, if `car_racing` is registered as a
  pixel-observation game (`framework.cnn_policy.register_pixel_obs_game`).
- The skip is applied only when the source of `CarRacing.reset`, `step` and the drawing
  methods matches one it was checked against: Gymnasium 1.0.0, 1.1.1, 1.2.3,
  1.3.0 and 1.4.0. Any other source renders as usual (slow, same results) and
  logs a warning. See `games/car_racing/render_skip.py`.

Measured on a heavily loaded 4-core machine with Gymnasium 1.4.0, one thread:

| What | With the image | Without |
|---|---|---|
| Env step, CPU time | 5.7–6.6 ms | 0.22 ms |
| 1000-step evaluation of a linear policy (the evolutionary policies), CPU time | 6.1–8.4 s | 0.18 s |
| SAC training step (batch 256, one update per step), wall clock | 18.6–23.3 steps/s | 25–36 steps/s |

---

## Observation space

The underlying `CarRacing-v3` environment uses 96×96×3 pixel observations. This integration extracts a compact feature vector instead — car-physics features plus track-relative perception features mirroring TMNF's `obs_spec.py` (see `games/tmnf/README.md`), so the agent can anticipate upcoming curves instead of only reacting to its own physics state. The perception features are derived at runtime from `env.unwrapped.track`, the list of `(alpha, beta, x, y)` centreline checkpoints `CarRacing-v3` already builds internally.

Defined in `games/car_racing/obs_spec.py`. 12 base features + 2×lookahead-points; 18 total by default (3 lookahead waypoints).

| Feature | Scale | Description |
|---|---|---|
| `speed` | 100.0 | Vehicle speed |
| `angular_vel` | 10.0 | Rotational velocity |
| `wheel_0_ang`–`wheel_3_ang` | 300.0 | Wheel angular velocities |
| `steering` | 1.0 | Current steering input [−1, 1] |
| `gas` | 1.0 | Current throttle input [0, 1] |
| `brake` | 1.0 | Current brake input [0, 1] |
| `lateral_offset_m` | 5.0 | Signed distance from track centreline (neg=left, pos=right) |
| `yaw_error_rad` | π | Track heading minus car heading, [−π, π] |
| `track_progress` | 1.0 | Fraction of the lap's centreline checkpoints passed, [0, 1] |
| `lookahead_{step}_lat` / `lookahead_{step}_yaw` | 5.0 / π | Across-track offset of the checkpoint from the car (positive = checkpoint to the right) / heading change at each lookahead checkpoint. Default: 3 points at checkpoint-index steps `[5, 15, 30]`. Configurable via `training_params.yaml`'s `n_lookahead_points` / `lookahead_step_spacing` (mirrors TMNF's issue #493 pattern) — see `games/car_racing/obs_spec.py::build_lookahead_steps()`. |

> **Behaviour change (fix to #508):** `lateral_offset_m` and the `lookahead_*_lat` features previously projected onto the along-track axis, so they did not measure sideways distance. They are now across-track (positive = right). Weights, checkpoints and experiments trained on CarRacing since #508 learned from the wrong feature and should be retrained; there is no compatibility switch.

---

## Action space

Continuous: `Box([-1, 0, 0], [1, 1, 1], shape=(3,))`

| Output | Range | Effect |
|---|---|---|
| `steer` | [−1, 1] | Full left to full right |
| `accel` | [0, 1] | Throttle |
| `brake` | [0, 1] | Braking force |

Discrete policies use a 9-cell grid: {brake, coast, accel} × {left, straight, right}.

---

## Rewards

Configured in `games/car_racing/config/reward_config.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | 1.0 | Multiplier applied to the raw per-step reward from Gymnasium's `CarRacing-v3`. The native signal is positive for track tiles driven over and turns negative if the episode ends without completing the track. |
| `step_penalty` | −0.1 | Flat per-step time cost added on top of the scaled native reward. Encourages faster completion. |
| `finish_bonus` | 100.0 | One-time reward when all track tiles have been visited. |
| `crash_threshold_m` | 25.0 | Off-track distance (world units): the Euclidean distance from the car to the nearest centreline point (not the `lateral_offset_m` observation feature). Steps beyond it are counted for the off-track analytics, and `off_track_patience_steps` consecutive such steps end the episode as a crash (see [Termination](#termination)). `0` or negative disables the termination. The road half-width is about 6.7, so the default only fires well off the road; values below about 8 can false-positive on the road because the distance is taken to discrete centreline points. Terminating charges the remaining-time cost (see [Termination](#termination)). |
| `off_track_patience_steps` | 25 | Consecutive steps the car must stay beyond `crash_threshold_m` before the episode ends (25 steps is about half a second at 50 steps/s). The run resets when the car is back within the threshold and at `reset()`. Values below 1 behave as 1. |

---

## Termination

An episode ends when one of these happens:

| `info["termination_reason"]` | `terminated` / `truncated` | Cause |
|---|---|---|
| `finish` | terminated | Lap completed (`finish_bonus` is granted). |
| `crash` | terminated | Either the car was farther than `crash_threshold_m` from the nearest centreline point for `off_track_patience_steps` consecutive steps, or Gymnasium ended the episode because the car left the whole playfield (far wider than the road). |
| `timeout` | truncated | The step cap (`in_game_episode_s` x 50) was reached. |

Gymnasium's `CarRacing-v3` on its own only ends an episode on a lap finish or a playfield exit, so before this check a car that left the road kept driving on grass until the step cap. The off-track crash is an ordinary `terminated=True`, so every training loop (including the SB3 path) handles it like any other early end.

**Reward.** Ending early must never beat staying on the grass, so the terminal step is charged the time cost of the steps that will not run: `reward += remaining_steps x grass_step_reward`, where `remaining_steps = max_episode_steps - step_count` and `grass_step_reward = native_reward_scale x (-0.1) + step_penalty` (the reward of a step that visits no tile; Gymnasium's `CarRacing.step` subtracts `0.1` on every step). With the default config that is `-0.2` per step. A car parked off-track therefore scores the same total as one idling on the grass to the step cap; termination only saves compute. The charge is applied in `CarRacingRewardCalculator.compute` (from `info["off_track_remaining_steps"]`, which the env sets only on this termination). Lap finish, playfield exit (Gymnasium's `-100`) and timeout are unchanged.

**Value-based learners.** The terminal charge depends on the step count, which is not in the observation, so the same off-track state can end with about -195 early (a crash around step 25 of 1000, at -0.2 per step) or about -5 late (a crash around step 975). Under discounting (`gamma` 0.99) the charge is also a much harsher effective crash penalty than idling out the episode would be: idling on the grass for 1000 steps is worth about -20 discounted, while the undiscounted lump is bootstrapped as one terminal reward. For `epsilon_greedy`, `ucb_q`, `neural_dqn` and the SB3 policies this means a noisy, step-dependent terminal reward. It never makes crashing attractive, and the episode-return policies (`genetic`, `cmaes`, `hill_climbing`) see exactly the right totals. `crash_threshold_m: 0` is the opt-out if it gets in the way.

**Opt-out.** `crash_threshold_m: 0` (or any negative value) switches the whole feature off: no off-track termination, no remaining-time charge, and the off-track analytics count nothing (off-track fraction `0`, `episode_ever_off_track` false). This restores the behaviour before the feature.

**Analytics.** The off-track fraction in `results.md` is still the share of an episode's steps beyond `crash_threshold_m`. With termination on, an episode that goes off track ends after `off_track_patience_steps` consecutive off-track steps, so its off-track fraction is bounded by roughly the patience window over the episode length (plus any non-consecutive excursions); compare it with runs trained before this change only with that in mind.


---

## Analytics

`results/results.md` reports the best episode return (headline), gas / brake / steering histograms and the speed trace of the best run, the reward curve with best-so-far and the 100-episode moving average against the "solved" threshold (900), and an off-track table (share of episodes that went off track and mean off-track step fraction, from `crash_threshold_m`) plus the termination breakdown (crash / lap finished / timeout; crash covers both the off-track termination and a playfield exit). The game declares `CAR_RACING_ANALYTICS` (`games/car_racing/analytics.py`): throttle plots on, path and finish-time panels off (the env reports no world position or finish time).

## Example commands

### Single experiment

```bash
python main.py my_car_run --game car_racing
```

Results are saved to `experiments/car_racing/my_car_run/results/`. Alongside the
generic reward/timing plots, `results.md` includes a **Reward Moving Average**
section — the mean episode reward over a trailing 100-episode window, checked
against CarRacing-v2's published "solved" benchmark (average reward >= 900 over
100 consecutive episodes; see `reward_moving_average.png`). This is the metric
to check after a long SAC/PPO run (e.g. `gs_sac.yaml`) instead of eyeballing the
raw per-episode scatter.

### Grid search

Create a YAML file with `game: car_racing` and list-valued parameters, then run:

```bash
python grid_search.py my_car_grid.yaml --game car_racing
```

Model the YAML structure on `games/torcs/config/grid_search_template.yaml`.

A checked-in `sac` config is available for a quick training-loop sanity check
against CarRacing's published "solved" benchmark (average reward >= 900 over
100 consecutive episodes):

```bash
python grid_search.py games/car_racing/config/gs_sac.yaml --game car_racing
```

---

## Supported policies

All policies in the framework work with CarRacing. Set `policy_type` in `games/car_racing/config/training_params.yaml`.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `hill_climbing` | Mutate-and-keep linear policy (WeightedLinearPolicy) | Good starting point; includes probe + cold-start phases |
| `neural_net` | MLP mutate-and-keep | Non-linear behaviour; configure `hidden_sizes` |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy | Classical RL baseline |
| `mcts` | UCT-style Q-learning (UCB1 exploration) | More systematic exploration than ε-greedy |
| `genetic` | Population of WeightedLinearPolicy, evolutionary crossover+mutation | Good for escaping local optima |
| `cmaes` | (μ/μ_w, λ)-CMA-ES over flat weight vector | Best general-purpose choice for linear policies |
| `neural_dqn` | Deep Q-network, experience replay, target network | Gradient-based neural training |
| `reinforce` | Monte Carlo policy gradient | Stochastic policy, simpler than DQN |
| `lstm` | LSTM + isotropic Gaussian ES | Useful when temporal memory matters |
| `ppo` | On-policy actor-critic, clipped surrogate + GAE (pure numpy) | On-policy gradient baseline; tune `clip_range`, `n_epochs`, `gae_lambda` |
| `sac` | Stable-Baselines3 Soft Actor-Critic | Off-policy, native continuous `Box` control; see `games/car_racing/config/gs_sac.yaml` for a reproducible starting config, not yet empirically validated against the solved benchmark (issue #482) |

Policy-specific hyperparameters go under `policy_params:` in `training_params.yaml`. See the root `README.md` or `games/tmnf/README.md` for full param reference.
