# Gymnasium MuJoCo (`gym_mujoco`)

[Gymnasium MuJoCo](https://gymnasium.farama.org/environments/mujoco/) locomotion
integration for the gamer-ai reinforcement learning framework: the standard
continuous-control benchmark suite. It runs entirely in-process (the `mujoco` wheel
from PyPI, no licence, no game binary), so it is a fast headless check for any
continuous-control policy change.

The five supported environments are selected with `map_name` in `training_params.yaml`:

| `map_name` | Obs dims | Action dims (bound) | Gymnasium step limit | Recommended `in_game_episode_s` | Solved (`reward_threshold`) |
|---|---|---|---|---|---|
| `Hopper-v5` | 11 | 3 (±1) | 1000 | `20.0` | 3800 |
| `HalfCheetah-v5` | 17 | 6 (±1) | 1000 | `20.0` | 4800 |
| `Walker2d-v5` | 17 | 6 (±1) | 1000 | `20.0` | none published |
| `Ant-v5` | 105 | 8 (±1) | 1000 | `20.0` | 6000 |
| `Humanoid-v5` | 348 | 17 (±0.4) | 1000 | `20.0` | none published |

The observation layouts are the **`-v5`** ones. Other version suffixes of these base names
resolve, but the env wrapper checks the observation length and raises if Gymnasium returns a
different layout (e.g. `Ant-v4` has 27 dims by default). Anything else (including classic-control
envs, which live in [`gym_classic`](../gym_classic/README.md)) raises a `ValueError` listing the
supported ids. Both games share [`framework/gym_support.py`](../../docs/framework/gym_support.md).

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

```bash
poetry install --with gym_mujoco,deep_rl     # or: pip install "gymnasium[mujoco]" stable-baselines3 sb3-contrib
python main.py smoke --game gym_mujoco --no-interrupt
```

`gym_mujoco` installs `gymnasium[mujoco]` (the `mujoco` wheel, no licence needed); `deep_rl`
installs Stable-Baselines3 + torch, which every supported policy needs (see
[Supported policies](#supported-policies)). If `mujoco` is missing the run stops at start-up with
an `ImportError` that names the install command, before any env is built. Rendering
(`render_mode: human`) additionally needs a GL backend (`glfw`, installed with the extra) and a
display; headless training does not.

---

## Running

```bash
python main.py my_hopper --game gym_mujoco                         # Hopper-v5 + SAC (the master default)
python main.py my_cheetah --game gym_mujoco --track HalfCheetah-v5 # pick another env
```

`--track` overrides `map_name`. The first run creates
`experiments/gym_mujoco/<policy_type>/<map_name>/<name>/` and copies both master configs in; edit
the experiment-local copies to tune.

---

## Configuration

| File | Purpose |
|---|---|
| `games/gym_mujoco/config/training_params.yaml` | Env choice, episode length, policy type and hyperparams |
| `games/gym_mujoco/config/reward_config.yaml` | Reward shaping knobs (see [Rewards](#rewards)) |
| `games/gym_mujoco/config/gs_*.yaml` | Grid-search templates (Hopper: SAC, PPO) |

`training_params.yaml` keys:

| Key | Default | Description |
|---|---|---|
| `map_name` | `Hopper-v5` | Environment id (see the table at the top). |
| `use_env_episode_length` | `true` | Run every env at its **native Gymnasium step limit** (1000 steps), so returns are comparable with published numbers. `false` takes the length from `in_game_episode_s`. Absent counts as `false`. |
| `in_game_episode_s` | `20.0` | Required by the framework; only sets the episode length when `use_env_episode_length` is `false`. The env is stepped at a **nominal 50 steps per second**, so the step cap is `in_game_episode_s × 50`; `20.0` reproduces Gymnasium's own 1000-step limit for every supported env. (The real simulation step is 8–50 ms depending on the env; the nominal rate only converts seconds to steps.) |
| `max_episode_steps` | *(unset)* | Optional exact step cap; overrides `in_game_episode_s`. |
| `discrete_levels` | `3` | Number of evenly spaced values per action dim in the `discrete_actions` table. Resolution of the `discrete_actions` table used by the table-based policies (see Supported policies); ignored by the SB3 policies. |
| `render_mode` | *(unset)* | Passed to `gymnasium.make` (`human` / `rgb_array`). |
| `speed` | `1.0` | Unused — there is no game-speed multiplier. |
| `policy_params.total_timesteps` | `5000` | SB3 env-step budget (the master is sized for a smoke run, about a minute on CPU; a real Hopper run wants ≥ 100 000 — see `gs_sac.yaml`). Without it the budget is `n_sims × steps_per_sim` (`steps_per_sim` default 1000). |
| `policy_params.buffer_size` | `100000` | Replay-buffer capacity for the off-policy policies (`sac`, `td3`). Bounded on purpose, see [Replay buffer size](#replay-buffer-size). |
| `n_sims`, `policy_type`, `policy_params`, … | | Standard framework keys; see the root `CLAUDE.md`. |

The training loop's 25 % → 100 % **episode-length ramp is off** for this game
(`env.get_episode_time_limit()` returns `None`), as in `gym_classic`: it is a racing-game speed-up
and would corrupt champion selection here.

---

## Observation space

Defined per env in `games/gym_mujoco/env_specs.py` (surfaced by `obs_spec.py`). Names follow the
Gymnasium layout documentation; the env raises if Gymnasium ever returns a different number of
dimensions than the spec declares.

MuJoCo observations are **unbounded**, so a feature's scale is not read off the space. Each scale
is a deliberate "typical large value" for that feature — a joint range, a healthy-state bound, or
the 99th-percentile magnitude seen under random actions — so a normalised feature mostly lies
within a few units of zero. The scale only affects the input normalisation (`obs / scale`), not the
environment.

| Env | Layout (scale) |
|---|---|
| `Hopper` (11) | `torso_z` (1.5), `torso_angle` (0.3), `thigh_angle` (1.0), `leg_angle` (1.0), `foot_angle` (0.8), `torso_vx` (3), `torso_vz` (3), `torso_angular_vel` (5), `thigh/leg/foot_angular_vel` (10 each) |
| `HalfCheetah` (17) | `torso_z` (1), `torso_angle` (1), six joint angles `bthigh … ffoot` (1 each), `torso_vx` (10), `torso_vz` (5), `torso_angular_vel` (10), six joint angular velocities (20 each) |
| `Walker2d` (17) | `torso_z` (1.5), `torso_angle` (1), six joint angles (thigh/leg 2, foot 1; right then left), `torso_vx/vz` (5), `torso_angular_vel` (5), six joint angular velocities (10; Gymnasium clips to ±10) |
| `Ant` (105) | `qpos[2:]` (13): `torso_z` (1), `torso_quat_w/x/y/z` (1), eight joint angles `hip_i/ankle_i` (0.6 / 1.2) · `qvel` (14): `torso_vx/vy/vz` (3), `torso_wx/wy/wz` (5), eight joint angular velocities (15) · `cfrc_ext` (78): 13 bodies × `fx fy fz tx ty tz` (1; Gymnasium clips contact forces to ±1) |
| `Humanoid` (348) | `qpos[2:]` (22): `torso_z` (1.5), quaternion (1), 17 joint angles (1.5) · `qvel` (23): `torso_vx/vy/vz` (3), `torso_wx/wy/wz` (7), 17 joint angular velocities (15) · `cinert` (130: 13 bodies × 10, scale 5; nearly constant) · `cvel` (78: 13 bodies × 6, scale 10) · `qfrc_actuator` (17, scale 100) · `cfrc_ext` (78: 13 bodies × 6, scale 100; heavy-tailed, individual contact spikes reach thousands) |

Ant and Humanoid feature names are generated per body (`front_left_leg_cfrc_fx`,
`right_thigh_cinert_mass`, …), so they stay unique and map back to the Gymnasium documentation.

---

## Action space

Every env exposes `action_space = Box(−1, 1, (n_heads,))` and `GymActionCodec`
(`framework/gym_support.py`) rescales each head independently onto that actuator's native bound
(Humanoid's `[−0.4, 0.4]`, the others `[−1, 1]`). The head names are the actuator names
(`thigh_torque`, `bthigh_torque`, `hip_4_torque`, …), in the model's actuator order — which for Ant
starts at `hip_4`, and for Humanoid has `abdomen_y` before `abdomen_z`.

Every head is genuinely continuous: there is no thresholding or binary head anywhere on this
path (an integration test drives each HalfCheetah head alone at an intermediate value and checks the
resulting states differ).

The `discrete_actions` table the adapter hands to policies is the full `discrete_levels ** k` grid
while that has at most 4096 rows (Hopper: 27 rows), otherwise `2k + 1` axis-aligned rows (zero action
and ±1 on each axis; Ant: 17 rows). No supported policy uses it.

---

## Rewards

Configured in `games/gym_mujoco/config/reward_config.yaml`. The environment's own reward is the
primary signal (forward velocity, a per-step "healthy" bonus, minus control and contact cost); the
defaults pass it through unchanged, so Gymnasium's published `reward_threshold`s apply.

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | `1.0` | Multiplier on Gymnasium's per-step reward. |
| `step_penalty` | `0.0` | Flat per-step time cost added on top of the scaled native reward. |
| `finish_bonus` | `0.0` | One-time reward on a successful terminal step. **Never fires**: locomotion has no goal state (`terminated` always means the robot fell). Present for config parity with the shared Gymnasium reward. |
| `crash_penalty` | `0.0` | One-time reward (use a negative value) when the robot falls and the env terminates as unhealthy (Hopper, Walker2d, Ant, Humanoid). Never fires for HalfCheetah, which cannot terminate. |

How a terminal step is classified (`info["termination_reason"]`, shown in the analytics report):

| Env | `terminated` means | `truncated` means |
|---|---|---|
| Hopper, Walker2d, Ant, Humanoid | `crash` (fell: torso height / angle out of the healthy range) | `timeout` (survived to the step cap — the success case) |
| HalfCheetah | never terminates | `timeout` |

Beware the standing-still local optimum: the healthy bonus (+1 per step on Hopper, Walker2d and
Ant; +5 on Humanoid) pays a policy that merely stays upright for the full episode about 1000 return on Hopper. The solved thresholds are only reachable by actually moving forward, and are only
meaningful with the default reward config.

---

## Supported policies

MuJoCo envs have 3–17 **continuous** action dimensions, and every dimension must be able to take
any value in `[−1, 1]`. The framework's own continuous policies were written for TMNF's
steer/accel/brake action: `WeightedLinearPolicy` and `NeuralNetPolicy` clip head 0 to `[−1, 1]` and
**threshold heads 1.. to `{0, 1}`** (verified in `framework/policies.py`). With `k > 1` heads that
leaves only head 0 continuous and every other joint a 2-level on/off signal, so `hill_climbing`,
`neural_net`, `genetic` (a population of `WeightedLinearPolicy`) and `cmaes` (CMA-ES over
`WeightedLinearPolicy` weights) cannot control a MuJoCo robot. `lstm` has the same problem (a
hard-coded tanh steer head plus two thresholded heads, `framework/lstm.py`). `neural_dqn` and
`reinforce` do **not**: they choose a row of the game's `discrete_actions` table, like `qr_dqn`,
`epsilon_greedy` and `ucb_q`, so they are not gated (see the table tier below). Fixing this properly
means a continuous-head variant of those policies, which changes their weight-file semantics, so it
is deliberately **not** part of this game; the SB3 policies already cover the use case.

`GymMujocoAdapter` registers this with
`register_continuous_action_incompatible("gym_mujoco", …, only={hill_climbing, neural_net, genetic, cmaes, lstm})`
(the `only` argument leaves the table-based policies allowed), so selecting a gated policy fails immediately (before any env is built) with a pointer to the
replacement:

```
ValueError: policy_type='genetic' is not compatible with game='gym_mujoco'. This policy uses the
continuous steer/accel/brake action encoding (first head clipped to [-1, 1], the rest thresholded
to binary), which does not match game 'gym_mujoco''s action space.  Use 'sac' instead.
```

| `policy_type` | Status | Notes |
|---|---|---|
| `sac`, `td3` | **supported** | Off-policy; the most sample-efficient on MuJoCo. `sac` is the safer first try. |
| `ppo`, `a2c` | **supported** | On-policy. |
| `recurrent_ppo` | **supported** | PPO with an LSTM policy. |
| `hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm` | gated off | Thresholded heads 1.. (above). |
| `alphazero_mcts` | gated off | The wrapper has no `clone()`. MuJoCo state is copyable via `qpos`/`qvel`, so a real `clone()` is possible future work. |
| `neural_dqn`, `reinforce`, `qr_dqn`, `epsilon_greedy`, `ucb_q` | runs, **not recommended** | Table-based tier, see below. |
| `sc2_*` | n/a | SC2 only. |

**Table-based tier (not recommended).** `neural_dqn`, `reinforce`, `qr_dqn`, `epsilon_greedy` and
`ucb_q` are not gated: they pick one row of the `discrete_actions` table and the codec sends that
row's per-joint values. The table is small and coarse: the full 3-level grid while `3**k ≤ 4096`
(Hopper 27 rows, HalfCheetah and Walker2d 729) and `2k + 1` axis-aligned rows otherwise (zero action
and ±1 on one joint at a time: Ant 17, Humanoid 35); `discrete_levels` changes the grid resolution.
Such a table cannot express coordinated multi-joint control (the axis-aligned ones move one joint at
a time), so these policies are not expected to learn locomotion, and the tabular ones would also
need `n_bins ** 11+` states. They are listed so the behaviour is not a surprise, not as a
recommendation. What was run: `neural_dqn` and `reinforce` each completed 30 short episodes through
`train_rl` on Hopper and on Humanoid (2-7 s, peak RSS 137-204 MB, with a 2000-transition replay
buffer for DQN); every table row was used (the most-used row had 4-8 % of the steps, so the policy
was not constant) and all episodes ended in `crash`, best returns 30-298, i.e. no learning
claim. `qr_dqn`, `epsilon_greedy` and `ucb_q` were run to completion on Hopper and Humanoid by the
reviewer of this PR; I did not re-run them.

### Replay buffer size

SB3's default `buffer_size` is 1 000 000 transitions, and the framework pickles the **whole**
allocated buffer to `*_sb3_replay_buffer.pkl` at every checkpoint and when training ends (off-policy
policies only). Each transition stores obs, next obs, action, reward, done and timeout as float32,
i.e. `4 · (2·obs_dim + act_dim + 3)` bytes: Hopper 112 B, HalfCheetah 172 B, Ant 884 B,
Humanoid 2 864 B (measured on SB3's `ReplayBuffer`). At the SB3 default that is about 2.8 GB for
one Humanoid run and 0.9 GB for Ant, per run and per grid combination. The master config and
`gs_sac.yaml` therefore set `buffer_size: 100000`, whose worst-case file is about **286 MB**
(Humanoid), 88 MB (Ant) and 11-17 MB for the small envs. It is independent of `total_timesteps`
(the smoke run's 5 000 steps never fill it; the file written is the allocated size either way), so
it does not affect the documented smoke. For long runs raise it deliberately (replay capacity
matters for SAC/TD3 on 10⁶-step runs) and budget the disk for `buffer_size × bytes per transition`;
`policy_params.checkpoint_freq` (default 10 000 steps; `0` disables periodic saves, a final one is
still written) sets how often the file is rewritten, and the rewrite is atomic, so peak disk use
during a save is about twice the file size.

The SB3 policies see the normalised `Box(−1, 1)` action space directly and observations divided
by the `ObsSpec` scales (`NormalizeObsWrapper`). Install with `poetry install --with deep_rl`.

### What was run

"Ran" means a real run through `GymMujocoAdapter` + `train_rl` + the SB3 loop on that env, then a
deterministic 300-step rollout of the saved model. The budgets below are **completion checks, not
quality claims** — 3 000 env steps for `sac`/`td3` (`learning_starts: 500`), 4 096 for the on-policy
policies (`n_steps: 1024`, `batch_size: 128` for `ppo` / `recurrent_ppo`, SB3 defaults for `a2c`),
single seed, one CPU thread. Cells show *best episode return / episodes completed*.

| `policy_type` | Hopper | HalfCheetah | Walker2d | Ant | Humanoid |
|---|---|---|---|---|---|
| `sac` | 238 / 63 | −123 / 3 | 482 / 55 | 12 / 13 | 411 / 92 |
| `td3` | 1015 / 75 | −150 / 3 | 515 / 38 | 569 / 9 | 195 / 205 (actions saturated at ±1) |
| `ppo` | 176 / 145 | −110 / 4 | 55 / 179 | −5 / 35 | 276 / 161 |
| `a2c` | 362 / 62 | −308 / 4 | 363 / 24 | 10 / 36 | 432 / 136 |
| `recurrent_ppo` | 178 / 146 | −225 / 4 | 43 / 167 | −10 / 11 | 295 / 156 |

* Every cell completed, wrote weights and produced `crash` / `timeout` outcomes as expected
  (HalfCheetah: only `timeout`; the others: mostly `crash` this early in training). In the
  rollouts, `td3` on Hopper and `a2c` on Walker2d had one head constant (pinned at a bound), and
  `td3` on Humanoid had all heads pinned (below).
* **`td3` on Humanoid at 3 000 steps is degenerate**: every output is pinned at ±1 with zero
  spread (a known early-training collapse of a tanh actor). Treat that cell as "runs, but this
  budget does not produce a usable policy"; it is not recommended without a longer budget or
  different hyperparameters.
* The 1015 for `td3`/Hopper is a single episode that **stood still for 1000 steps** (the healthy
  bonus), not locomotion.
* At these budgets the on-policy policies output near-zero actions (std about 0.002-0.03); they
  have barely left their initial policy, so these cells only show that the wiring works. Learning
  is checked separately below.

### Evidence of learning

Longer manual runs (single seed, one or two CPU threads) to check that the policies actually move
the robot and that actions are not pinned or constant. Cells: best episode return over the run,
the return of a deterministic rollout of the final model, and the spread of its actions.

| Run | Wall time | Best episode return | Final-model rollout | Actions in the rollout |
|---|---|---|---|---|
| `sac`, Hopper, 15 000 steps | 275 s | 272 (213 episodes, a random policy gets ~20) | 266 over 116 steps | every head varies (std 0.42-0.44), 0.6 % at the bound |
| `td3`, Hopper, 15 000 steps | 234 s | 219 (380 episodes) | 183 over 93 steps | std mean 0.42, 42 % at the bound, one head pinned at a bound |
| `ppo`, HalfCheetah, 100 000 steps | 91 s | 320 (start about -350) | 280 over 300 steps | every head varies (std 0.16-0.50), 18 % at the bound |
| `a2c`, HalfCheetah, 100 000 steps (`n_steps: 32`) | 85 s | 153 (start about -350) | -36 over 300 steps | every head varies (std 0.54-0.80), 48 % at the bound |
| `recurrent_ppo`, Hopper, 30 000 steps | 552 s | 300 (428 episodes) | 200 over 91 steps | every head varies (std 0.15-0.19), 0 % at the bound |
| `a2c`, Hopper, 50 000 steps | 62 s | 358 (1231 episodes) | 168 over 86 steps | one head pinned at a bound, 67 % at the bound |

All of them are far from the solved thresholds: the point is only that returns rise above the
untrained level and the policies drive several heads. `a2c` on Hopper is the weakest result (one of
three heads is pinned at a bound in the rollout and the mean return barely moves); it is listed as
supported because it clearly learns on HalfCheetah and drives all heads there, but expect `sac`,
`ppo` or `td3` to be the better choices. The smoke run itself (master config, SAC on Hopper, 5 000
steps, ~1 minute on 2 CPU threads) reaches a best episode return of about 230-240.

---

## Example commands

```bash
# Smoke run (Hopper + SAC, 5 000 steps: ~1 minute on 2 CPU threads)
python main.py smoke --game gym_mujoco --no-interrupt

# A different env / policy: edit the master (or the experiment-local copy) first, e.g.
#   map_name: HalfCheetah-v5, policy_type: ppo, policy_params: {total_timesteps: 200000}
python main.py cheetah --game gym_mujoco --track HalfCheetah-v5 --no-interrupt

# Grid search (templates are Hopper-v5)
python grid_search.py games/gym_mujoco/config/gs_sac.yaml --game gym_mujoco --no-interrupt
python grid_search.py games/gym_mujoco/config/gs_ppo.yaml --game gym_mujoco --no-interrupt
```

To sweep environments, make `map_name` a list in a grid file; each env gets its own summary.

---

## Known limitations

* **Only SB3 policies are recommended.** The framework's evolutionary / linear policies and `lstm` are gated off,
  and the table-based ones are not recommended (see [Supported policies](#supported-policies)). A continuous-head variant of `WeightedLinearPolicy` /
  `NeuralNetPolicy` would lift that, and is follow-up work.
* **Training budget is env steps.** `n_sims` is only the fallback (`n_sims × 1000`); set
  `policy_params.total_timesteps`. The master's 5 000 is a smoke budget; real MuJoCo results need
  10⁵–10⁶ steps.
* **Single-run variance.** Starting states and SB3 exploration are unseeded unless
  `policy_params.seed` is set.
* **Analytics under SB3.** SB3 owns the rollout loop, so the report's outcome counts come from the
  terminal step's `info["termination_reason"]` (crash = fell, timeout = reached the step cap), and
  "Mean steps per simulation" is per episode. There is no action histogram (continuous,
  high-dimensional actions). The "best" champion follows the shaped return.
* **No `clone()`**, hence no `alphazero_mcts`.
* **Heavy-tailed Humanoid features.** `cfrc_ext` / `qfrc_actuator` spike far beyond their scale on
  contact; no clipping is applied (a normalisation choice, not an environment property).
