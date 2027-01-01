# Gymnasium classic control (`gym_classic`)

[Gymnasium classic-control](https://gymnasium.farama.org/environments/classic_control/)
and Box2D `LunarLander` integration for the gamer-ai reinforcement learning framework.
The environments are the standard RL sanity checks every library benchmarks on. They run
entirely inside Python (no game binary), so they make a fast, headless smoke test for any
policy change.

The five supported environments are selected with `map_name` in `training_params.yaml`:

| `map_name` | Obs dims | Action space | `discrete_actions` rows | Gymnasium step limit | Recommended `in_game_episode_s` | Solved (`reward_threshold`) |
|---|---|---|---|---|---|---|
| `CartPole-v1` | 4 | `Discrete(2)` | 2 | 500 | `10.0` | 475 |
| `MountainCar-v0` | 2 | `Discrete(3)` | 3 | 200 | `4.0` | −110 |
| `Acrobot-v1` | 6 | `Discrete(3)` | 3 | 500 | `10.0` | −100 |
| `Pendulum-v1` | 3 | `Box(−2, 2, (1,))` | 5 (torque levels) | 200 | `4.0` | none published |
| `LunarLander-v3` | 8 | `Discrete(4)` | 4 | 1000 | `20.0` | 200 |

Other version suffixes of these base names (e.g. `CartPole-v0`, `LunarLander-v2`) resolve too.
Anything else (including MuJoCo envs) raises a `ValueError` listing the supported ids — MuJoCo is
planned as a separate `gym_mujoco` game that reuses [`framework/gym_support.py`](../../docs/framework/gym_support.md).

- [Installation](#installation)
- [Running](#running)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Supported policies](#supported-policies)
- [Example commands](#example-commands)
- [Known limitations](#known-limitations)

---

## Installation

The four classic-control environments need only the core `gymnasium` dependency that every
install already has — no extra, no binary:

```bash
poetry install
python main.py smoke --game gym_classic --no-interrupt
```

Optional extras:

| Need | Install |
|---|---|
| `LunarLander-v3` (Box2D physics) | `poetry install --with car_racing` or `pip install "gymnasium[box2d]"` |
| `render_mode: human` (pygame window) | `poetry install --with gym_classic` |
| SB3-backed policies (`ppo`, `a2c`, `sac`, `td3`, `qr_dqn`, `recurrent_ppo`) | `poetry install --with deep_rl` |

If you select `LunarLander-*` without Box2D installed, the run stops at start-up with an
`ImportError` that names the install command (it is checked before any env is built).

---

## Running

```bash
python main.py my_cartpole --game gym_classic                      # CartPole-v1 (the master default)
python main.py my_pendulum --game gym_classic --track Pendulum-v1  # pick another env
```

`--track` overrides `map_name`. The first run creates
`experiments/gym_classic/<policy_type>/<map_name>/<name>/` and copies both master configs in;
edit the experiment-local copies to tune.

---

## Configuration

| File | Purpose |
|---|---|
| `games/gym_classic/config/training_params.yaml` | Env choice, episode length, policy type and hyperparams |
| `games/gym_classic/config/reward_config.yaml` | Reward shaping knobs (see [Rewards](#rewards)) |
| `games/gym_classic/config/gs_*.yaml` | Grid-search templates (CartPole: genetic, CMA-ES, DQN) |

`training_params.yaml` keys:

| Key | Default | Description |
|---|---|---|
| `map_name` | `CartPole-v1` | Environment id (see the table at the top). |
| `use_env_episode_length` | `true` | Run every env at its **native Gymnasium step limit** (CartPole 500, MountainCar 200, Acrobot 500, Pendulum 200, LunarLander 1000), so returns are comparable with published numbers. Set `false` to take the length from `in_game_episode_s`. Absent counts as `false`. |
| `in_game_episode_s` | `10.0` | Required by the framework. Only sets the episode length when `use_env_episode_length` is `false`: the env is then stepped at a **nominal 50 steps per second**, so the step cap is `in_game_episode_s × 50`. The recommended values in the table above reproduce the native limits. |
| `max_episode_steps` | *(unset)* | Optional exact step cap; overrides both settings above. |
| `discrete_levels` | `5` | Number of evenly spaced torque values in the `discrete_actions` table of `Pendulum-v1` (used by `epsilon_greedy`, `ucb_q`, `neural_dqn`, `reinforce`, `lstm`). Ignored by `Discrete` envs. |
| `render_mode` | *(unset)* | Passed to `gymnasium.make` (`human` / `rgb_array`). `human` needs pygame. |
| `speed` | `1.0` | Unused — there is no game-speed multiplier. |
| `n_sims`, `policy_type`, `policy_params`, … | | Standard framework keys; see the root `CLAUDE.md`. |

The master config is sized to finish in a few seconds: 20 generations of a 10-individual
`genetic` population on CartPole-v1.

The training loop's 25 % → 100 % **episode-length ramp is deliberately off** for this game
(`env.get_episode_time_limit()` returns `None`). The ramp is a racing-game speed-up; here it
would corrupt champion selection for negative-reward envs (MountainCar, Acrobot, Pendulum), where a
short early episode always scores "better" than a full-length one.

---

## Observation space

Defined per env in `games/gym_classic/obs_spec.py` (built from `env_specs.py`); each feature's
scale is the divisor policies normalise by. The env raises if Gymnasium ever returns a different
number of dimensions than the spec declares.

| Env | Features (scale) |
|---|---|
| `CartPole` | `cart_position` (2.4), `cart_velocity` (3.0), `pole_angle` (0.2095), `pole_angular_velocity` (3.5) |
| `MountainCar` | `position` (1.2), `velocity` (0.07) |
| `Acrobot` | `cos_theta1`, `sin_theta1`, `cos_theta2`, `sin_theta2` (1.0 each), `theta1_dot` (4π), `theta2_dot` (9π) |
| `Pendulum` | `cos_theta` (1.0), `sin_theta` (1.0), `theta_dot` (8.0) |
| `LunarLander` | `x` (1.5), `y` (1.5), `x_velocity` (5.0), `y_velocity` (5.0), `angle` (π), `angular_velocity` (5.0), `left_leg_contact` (1.0), `right_leg_contact` (1.0) |

---

## Action space

The framework's policies assume particular action encodings, so every env here exposes
`action_space = Box(−1, 1, (n_heads,))` and translates in `GymActionCodec`
(`framework/gym_support.py`):

* **`Discrete(n)` envs** — one head, `["action"]`. The value (clipped to `[−1, 1]`) falls into one of `n`
  equal-width bins and that bin's index is sent to the env. `discrete_actions` is
  the column of the `n` bin centres, so table-based policies (`epsilon_greedy`, `ucb_q`,
  `neural_dqn`, `reinforce`, `lstm`) pick an index directly and the codec maps it back unchanged.
* **`Pendulum-v1` (`Box`)** — one head, `["action_0"]`. The value is rescaled from `[−1, 1]` onto the
  torque range `[−2, 2]`. `discrete_actions` has `discrete_levels` (default 5) evenly spaced torques.

There is no "integer-valued means index" shortcut: `0.0` and `1.0` are legitimate continuous
outputs, so the mapping is the same for every policy.

For the Discrete envs the single linear/MLP score is mapped **ordinally** onto the action list:

| Env | Actions in index order |
|---|---|
| CartPole | push left, push right |
| MountainCar | push left, no push, push right |
| Acrobot | torque −1, 0, +1 |
| LunarLander | no-op, fire left engine, fire main engine, fire right engine |

That ordering is natural for the first three (a score "between" left and right is "do nothing"/
"zero torque"). For LunarLander it is arbitrary, which handicaps `hill_climbing` / `neural_net` /
`genetic` / `cmaes`; prefer `neural_dqn` or `reinforce` there, which choose among the indices
without an ordering assumption.

---

## Rewards

Configured in `games/gym_classic/config/reward_config.yaml`. The environment's own reward is the
primary signal; the defaults pass it through unchanged, so the published "solved" thresholds apply.

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | `1.0` | Multiplier on Gymnasium's per-step reward (CartPole +1 per step survived; MountainCar / Acrobot −1 per step; Pendulum a negative angle/velocity/torque cost; LunarLander a shaped landing reward). |
| `step_penalty` | `0.0` | Flat per-step time cost added on top of the scaled native reward. |
| `finish_bonus` | `0.0` | One-time reward on a successful terminal step: MountainCar reaching the flag, Acrobot swinging above the target height, LunarLander coming to rest (native terminal reward ≥ +100). Never fires for CartPole or Pendulum. |
| `crash_penalty` | `0.0` | One-time reward (use a negative value) on a failure terminal step: CartPole pole falling / cart leaving the track, LunarLander crashing or leaving the screen (native terminal reward < +100). Never fires for MountainCar, Acrobot or Pendulum. |

How a terminal step is classified (`info["termination_reason"]`, also shown in the analytics report):

| Env | `terminated` means | `truncated` means |
|---|---|---|
| CartPole | `crash` (failure) | `timeout` (survived to the step limit — the success case) |
| MountainCar, Acrobot | `finish` | `timeout` |
| Pendulum | never terminates | `timeout` |
| LunarLander | `finish` if native reward ≥ +100, else `crash` | `timeout` |

Comparing against the "solved" thresholds is only meaningful with the default reward config — any
shaping changes the return scale. The analytics report draws the threshold line and a
100-episode rolling mean when Gymnasium publishes one.

---

## Supported policies

"Ran" means a real `python main.py … --game gym_classic` run to completion on that env at a
smoke-level budget (20–30 generations / episodes, or 1 500–3 000 env steps for the SB3 policies),
checked for every policy × env cell below; it is not a claim about final quality. Only CartPole with
`genetic` / `cmaes` was run long enough to see a policy reach the environment's own cap (500).

| `policy_type` | CartPole | MountainCar | Acrobot | Pendulum | LunarLander | Notes |
|---|---|---|---|---|---|---|
| `hill_climbing` | ran | ran | ran | ran | ran | One head, no probe/cold-start phase. |
| `neural_net` | ran | ran | ran | ran | ran | |
| `genetic` | ran | ran | ran | ran | ran | Reached the 500 cap on CartPole in most but not all repeat runs (see [Known limitations](#known-limitations)). |
| `cmaes` | ran | ran | ran | ran | ran | Reached the 500 cap on CartPole in 30 of 30 repeat runs at 15 generations × 10 individuals. |
| `epsilon_greedy` | ran | ran | ran | ran | ran | Tabular; state space is `n_bins ** obs_dim` (default `n_bins: 4`, [how states are formed](../../docs/policies/hyperparameters.md#how-states-are-formed)). |
| `ucb_q` | ran | ran | ran | ran | ran | Same tabular caveat. |
| `neural_dqn` | ran | ran | ran | ran | ran | Size runs in env steps, not episodes. |
| `reinforce` | ran | ran | ran | ran | ran | |
| `lstm` | ran | ran | ran | ran | ran | |
| `ppo`, `a2c`, `sac`, `td3`, `qr_dqn`, `recurrent_ppo` | ran | ran | ran | ran | ran | Need `poetry install --with deep_rl`. Ran for 1 500–3 000 env steps each (a completion check only — MountainCar and Acrobot returned the no-progress floor at that budget). They see the normalised `Box(−1, 1)` action space and the codec bins it for Discrete envs. |
| `alphazero_mcts` | gated off | gated off | gated off | gated off | gated off | `compatible_with("gym_classic")` is `False`: the env wrapper has no `clone()`. The underlying Gymnasium envs are plain Python and could be made cloneable; that is future work. |

`hill_climbing`'s result at a 20-episode budget is not representative: it has no cold-start phase
here (`build_probe` returns `None`), so it is a single random start plus 20 mutations.

Policy-specific hyperparameters go under `policy_params:`; see the root `CLAUDE.md`.

---

## Example commands

```bash
# Single experiment (finishes in a few seconds with the master defaults)
python main.py my_cartpole --game gym_classic --no-interrupt

# A different env / policy: edit the master (or the experiment-local copy) first, e.g.
#   map_name: Pendulum-v1, policy_type: cmaes, n_sims: 60   (episodes run at Pendulum's native 200 steps)
python main.py pend --game gym_classic --track Pendulum-v1 --no-interrupt

# Grid search (templates are CartPole-v1)
python grid_search.py games/gym_classic/config/gs_cmaes.yaml --game gym_classic --no-interrupt
python grid_search.py games/gym_classic/config/gs_genetic.yaml --game gym_classic --no-interrupt
python grid_search.py games/gym_classic/config/gs_neural_dqn.yaml --game gym_classic --no-interrupt
```

To sweep environments, make `map_name` a list in a grid file; each env gets its own summary.

---

## Known limitations

* **Single-run variance.** Starting states are random and unseeded, so one episode's return is
  noisy. `genetic` starts from one random linear policy and mutates it with a small fixed step
  (`mutation_scale: 0.05`); 2 of 57 repeat CartPole runs at 15 generations × 10 individuals stayed near
  the ~11-step "always push one way" floor. `cmaes` adapts its step size and cleared 100 in 30 of 30
  runs of the same budget.
* **Population policies** (`genetic`, `cmaes`, `lstm`): `total_steps` in the analytics report is
  summed over the whole generation, and the recorded `termination_reason` is that of the last
  individual evaluated, not the best one (both are framework conventions). The "Steps per
  Simulation" and "Episode Outcomes" plots reflect that.
* **Reward and the "best" champion.** The framework keeps the best-return policy; with the
  default config that is the same as the best env score. If you add `step_penalty` or bonuses,
  "best" follows the shaped return.
* **Multi-dimensional `Box` action spaces** are supported by `GymActionCodec` (rescaling, table
  construction) but no env in this game uses one. `WeightedLinearPolicy` / `NeuralNetPolicy`
  threshold heads 1.. to `{0, 1}` (the steer/accel/brake convention), so they cannot express
  continuous values on those heads; that matters for the MuJoCo follow-up.
