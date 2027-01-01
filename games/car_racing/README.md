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
- [Standard score](#standard-score)
- [Held-out evaluation](#held-out-evaluation)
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
| `lookahead_{step}_lat` / `lookahead_{step}_yaw` | 3.5 × step (17.5, 52.5, 105) / π | Across-track offset of the checkpoint from the car (positive = checkpoint to the right) / heading change at each lookahead checkpoint. Default: 3 points at checkpoint-index steps `[5, 15, 30]`. Configurable via `training_params.yaml`'s `n_lookahead_points` / `lookahead_step_spacing` (mirrors TMNF's issue #493 pattern) — see `games/car_racing/obs_spec.py::build_lookahead_steps()`. |

> **Behaviour change (fix to #508):** `lateral_offset_m` and the `lookahead_*_lat` features previously projected onto the along-track axis, so they did not measure sideways distance. They are now across-track (positive = right). Weights, checkpoints and experiments trained on CarRacing since #508 learned from the wrong feature and should be retrained; there is no compatibility switch.

> **Scale change (#716):** `lookahead_{step}_lat` was scaled by 5.0, the scale of the car's own offset, and reached about 20 times that. Its scale is now the distance ahead along the road (`step × 3.5` units, 3.5 being the spacing of the track's checkpoints), so on the road it stays within about ±1. The values the env returns are unchanged, and left and right are symmetric (positive = waypoint to the right).
>
> **Policies saved before the change keep working.** On resume and `--eval`, a saved policy (weights, Q-table or SB3 model) is loaded with the scales in its `policy_weights_obs_scales.json`, or with 5.0 if it has no such file, and stays on them. A new run, or one started over with `--re-initialize`, uses and records the new scales (`--re-initialize` resumes an SB3 crash checkpoint rather than starting over, so that keeps its scales too). To train an old policy's experiment on the new scales, use a new experiment name. `warm_start_from` an SB3 run on the old scales is refused. A saved policy whose scale file exists but cannot be read is refused: restore the file, or start over. If you copy a policy made since the change to another folder, copy that file with it; without it the policy is read as an old one.
>
> Left bends are more common than right ones, because the track is a loop driven counter-clockwise. A random policy never leaves the start, where the road bends left, so it sees almost only negative values far ahead.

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
| `finish_bonus` | 100.0 | One-time reward when all track tiles have been visited (see [Standard score](#standard-score) for what finishing needs). |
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

## Standard score

The training reward is **not** the CarRacing score that published results and the "solved" line (mean of 900 or more over 100 episodes) use.

With the default config the training (shaped) reward of an episode is

```
shaped = native_reward_scale x native + step_penalty x steps
         + finish_bonus (if finished)
         + remaining_steps x (native_reward_scale x (-0.1) + step_penalty)   (off-track crash only)
```

where `native` is the sum of Gymnasium's own step rewards: `+1000/N` per new tile (N tiles on the track), `-0.1` per step, and `-100` on the step the car leaves the playfield. For a finished lap of T steps the standard score is `1000 - 0.1T` and the default shaped reward is `1100 - 0.2T`.

Every episode therefore also records:

| Field (`game_extras`) | Meaning |
|---|---|
| `native_return` | Sum of Gymnasium's step rewards. |
| `standard_score` | `native_return`, Gymnasium's score. If this repo's off-track cut-off ended the episode (training), it is an **estimate** that takes 0.1 off for each step not run: too high if the car would have left the playfield (-100), too low if it would have come back and visited more tiles. |
| `standard_score_estimated` | `standard_score` is such an estimate (shown as `~` in `results.md` and as a cross in `standard_score.png`). |
| `off_track_cutoff` | The off-track cut-off fired (in `--eval`: training would have cut off here). |
| `tiles_visited`, `tiles_total` | Track tiles driven over, and tiles on the track. |
| `lap_completed` | The episode ended by finishing the lap. |

A finished lap also sets `finish_time_s` (steps / 50). The same values are on the training log line. For population policies (`genetic`) a `greedy_sims` record holds the values of the generation's best individual (its last episode when `eval_episodes` is above 1), while `reward` is that individual's mean.

**Episode length.** The score is the published one only with the default 20 s episode (`in_game_episode_s: 20`, 1000 steps). With another length, `--eval` adds a `note` to its summary and `results.md` does not judge the 900 line.

**What finishing needs.** In Gymnasium 1.4.0 a lap ends only when **every** tile has been visited. `lap_complete_percent` (default 0.95) has no effect: its check (`FrictionDetector._contact` in `gymnasium/envs/box2d/car_racing.py`) runs only on the *first* visit of tile 0, and the car starts on tile 0, so that visit happens during `reset()`.

## Held-out evaluation

```bash
python main.py <experiment> --game car_racing --eval                      # final model, 100 tracks
python main.py <experiment> --game car_racing --eval --eval-model best --num-episodes 100
python main.py experiments/car_racing/sac/car_racing/<name> --game car_racing --eval   # by directory
python -m framework.compare_eval a/results/eval_final.json b/results/eval_final.json   # paired, same tracks
```

`<experiment>` is a name or an experiment directory. A name is looked up under every `policy_type` and track (as in training; see "Naming an experiment" in the root README); a grid-search combination is `<base_name>/<params>`.

- **Tracks:** seeds `1_000_000_000 + i`, `i = 0 .. num_episodes-1` (default 100, at most 10 000). Training never uses them: it resets without a seed (OS entropy), or, for SB3 with `policy_params.seed`, from that seed's stream. A training seed inside the reserved range is rejected.
- **Environment:** built by the game adapter from the experiment's own `training_params.yaml` and `reward_config.yaml`, with the same observation wrappers as training. Actions are deterministic. Nothing is trained or changed.
- **No off-track cut-off:** each episode plays on as in plain `CarRacing-v3`, so `standard_score` is exact (`estimated_episodes` in the summary is 0). The shaped `reward` comes from the same rollout: it is what training would have recorded, with the cut-off's charge at the step where it would have fired (`off_track_cutoff`, counted as `off_track_cutoffs`) and nothing after. `steps`, tiles, lap completion and lap time describe the whole rollout, so a car that gets back after that point can still complete the lap.
- **Which saved file** (`--eval-model`; `final` and `best` are for SB3 policies):
  - `final` (default): `policy_weights_sb3_checkpoint.zip`, the state at the last checkpoint (every `checkpoint_freq` steps and at a clean end of training).
  - `best`: `policy_weights_sb3_model.zip`, saved when a **single training episode** beat the best shaped reward so far, so it is partly a lucky track. After a plain resume (no `scripts/long_run.py` budget) "so far" starts again from that invocation.
  - `hill_climbing`, `genetic` and `neural_net` have only their champion (`policy_weights.yaml`); `--eval-model` is rejected for them. `cmaes` scores its champion, or with `--eval-model mean` its search mean (`policy_weights_mean.yaml`). `--eval` takes only the SB3 policies and these four: `reinforce`, `lstm`, `neural_dqn` and the Q-table policies (`epsilon_greedy`, `ucb_q`) are not supported.
- **Output:** `results/eval_<final|best|champion|mean>.json` (or `--eval-output PATH`): for SB3 policies `action_selection` (deterministic), per-episode rows, `settings` (track and episode step cap), and a summary with mean, standard deviation and median of the standard score, the share at 900 or more, the lap completion rate and lap time (finished laps only), plus the shaped reward. The summary is also printed. Running it twice on the same files and machine gives the same output.

`--eval` works the same way for `gym_classic` and `gym_mujoco` (their reward statistics; no lap or 900-line fields).

---

To continue training a saved model under a new experiment name, for example with a
different `step_penalty`, set `policy_params.warm_start_from` (SB3 policies; see
[warm start](../../docs/policies/README.md#warm-start)).

## Analytics

`results/results.md` reports the best shaped episode return (headline), gas / brake / steering histograms and the speed trace of the best run, the shaped reward curve with best-so-far and its 100-episode moving average, a [standard score](#standard-score) section (mean, median, share at 900 or more, laps, lap time and a plot over the recorded training episodes; runs recorded before these fields say so instead), and an off-track table (share of episodes that went off track and mean off-track step fraction, from `crash_threshold_m`) plus the termination breakdown (crash / lap finished / timeout; crash covers both the off-track termination and a playfield exit). The game declares `CAR_RACING_ANALYTICS` (`games/car_racing/analytics.py`): throttle plots on, path and racing finish-time panels off (the env reports no world position; lap time is a column of the greedy table). Grid-search summaries and `cross_grid_report.py` rank by the shaped reward.

## Example commands

### Single experiment

```bash
python main.py my_car_run --game car_racing
```

Results are saved to `experiments/car_racing/<policy_type>/car_racing/my_car_run/results/`.
To check a long SAC/PPO run (e.g. `gs_sac.yaml`) against the "solved" line, run
the [held-out evaluation](#held-out-evaluation); the training curves include
exploration noise.

### Grid search

Create a YAML file with `game: car_racing` and list-valued parameters, then run:

```bash
python grid_search.py my_car_grid.yaml --game car_racing
```

Model the YAML structure on `games/torcs/config/grid_search_template.yaml`.

A checked-in `sac` config is available for a training-loop sanity check against
CarRacing's published "solved" line (mean [standard score](#standard-score) of
900 or more over 100 episodes):

```bash
python grid_search.py games/car_racing/config/gs_sac.yaml --game car_racing
```

---

## Supported policies

Set `policy_type` in `games/car_racing/config/training_params.yaml`. `tests/test_readme_policies.py` checks that every
row can be constructed, and `tests/test_car_racing_policies.py` that each trains on the real env.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `hill_climbing` | Mutate-and-keep linear policy (WeightedLinearPolicy) | Good starting point; no probe / cold-start phase on this game. Takes the [linear output options](#linear-output-options) |
| `neural_net` | MLP mutate-and-keep | Non-linear behaviour; configure `hidden_sizes`. Gas and brake are on/off |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy | Classical RL baseline |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) | More systematic exploration than ε-greedy |
| `genetic` | Population of WeightedLinearPolicy, evolutionary crossover+mutation | Master-config default. Takes the linear output options |
| `cmaes` | (μ/μ_w, λ)-CMA-ES over the linear policy's weights | See [CMA-ES run](#cma-es-run). Takes the linear output options |
| `neural_dqn` | Deep Q-network, experience replay, target network | Picks from the 9-cell discrete grid |
| `reinforce` | Monte Carlo policy gradient | Picks from the 9-cell discrete grid |
| `lstm` | LSTM + isotropic Gaussian ES | Useful when temporal memory matters. Gas and brake are on/off |
| `ppo` | Stable-Baselines3 PPO | Needs `--with deep_rl` |
| `sac` | Stable-Baselines3 Soft Actor-Critic | Needs `--with deep_rl`. Off-policy, native continuous `Box` control; see `games/car_racing/config/gs_sac.yaml` |

Policy-specific hyperparameters go under `policy_params:` in `training_params.yaml`; see
[`docs/policies/hyperparameters.md`](../../docs/policies/hyperparameters.md).

### Linear output options

For `hill_climbing`, `genetic` and `cmaes`, in `policy_params`:

| Key | Code default | CarRacing configs | Effect |
|---|---|---|---|
| `bias_term` | `false` | `true` | One constant weight per head, stored as `bias` |
| `proportional_pedals` | `false` | `true` | Gas and brake are the score clipped to [0, 1] instead of on/off at 0 |

With both on a policy has 3 x (18 + 1) = **57 weights** (54 without). The weights file records the options that are
on, and loading it with different ones raises an error. Experiment folders created before these keys existed have
neither in their `training_params.yaml`, so they load and drive as before.

### CMA-ES run

```bash
python grid_search.py games/car_racing/config/gs_cmaes.yaml --game car_racing --no-interrupt
python main.py experiments/car_racing/cmaes/car_racing/gs_car_racing_cmaes_v2 --game car_racing --eval
# the search mean instead of the champion:
python main.py experiments/car_racing/cmaes/car_racing/gs_car_racing_cmaes_v2 --game car_racing --eval --eval-model mean
```

| Setting | Value | Why |
|---|---|---|
| `population_size` | 32 | About twice the default for 57 weights, for a less noisy ranking |
| `eval_episodes` | 8 | Tracks differ a lot; 4 episodes rank poorly |
| `common_episode_seeds` | on | Every candidate of a generation drives the same tracks (never a held-out one) |
| `champion_confirm_episodes` | 20 | A lucky candidate must win again on fresh tracks before it takes the title |
| `initial_sigma` | 0.1 | Some normalised observations reach several units, so larger steps saturate the outputs |
| `initial_accel_bias`, `initial_brake_bias` | 0.5, -0.5 | A zero mean barely moves; this one drives forward from the start |
| `n_sims`, `n_workers` | 1000, 2 | 5 to 14 hours on 2 cores, depending on load (estimate) |

`policy_weights_mean.yaml` (the search mean) is written every generation next to the champion;
`--eval-model mean` scores it.
`common_episode_seeds` also works with `genetic` and `lstm` on this game.
