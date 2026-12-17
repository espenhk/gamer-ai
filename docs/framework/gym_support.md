# `framework/gym_support.py` — shared plumbing for Gymnasium-backed games

**Source:** `framework/gym_support.py` · **Used by:** `games/gym_classic/`
and `games/gym_mujoco/`

Several games are thin wrappers over `gymnasium.make(<id>)`. The pieces
they all need live here so a new Gymnasium family only supplies a table of
per-env facts and a few lines of glue. This is a helper module, not a
protocol: nothing in the training loop depends on it.

| Piece | What it does |
|---|---|
| `obs_spec_from_box_space(space, names=, scales=, descriptions=, prefix=)` | Build an [`ObsSpec`](obs_spec.md) from a flat `Box` observation space. Missing names become `<prefix>_000…`; missing scales become `max(|low|, |high|)` for finite bounds and `1.0` for unbounded/zero-range dims. Hand-written names/scales must match the space's dimensionality. |
| `GymActionCodec(action_space, head_names=, n_levels=, max_table_rows=)` | Translate between the framework's action encoding and a `Discrete` or `Box` action space; builds the `discrete_actions` table. |
| `GymRewardConfig` / `GymRewardCalculator` | Native reward × `native_reward_scale`, plus `step_penalty`, `finish_bonus`, `crash_penalty`. `from_yaml` **rejects unknown keys**. Subclass the config in your game to keep a game-named class (`grid_search` templates are validated against it). |
| `GymnasiumEnv(env_id, obs_dim=, codec=, reward_calc=, max_episode_steps=, steps_per_second=, classify_termination=, make_kwargs=, render_mode=, scale_episode_length=)` | The [`BaseGameEnv`](base_env.md) wrapper. |

## Action encoding

Every env built on `GymnasiumEnv` exposes `action_space = Box(-1, 1, (n_heads,))`:

* `Discrete(n)` → one head; `[-1, 1]` is split into `n` equal-width bins and
  the index of the bin containing the value is sent to the env
  (`Discrete(start=s)` offsets are honoured). Bin edges belong to the upper
  bin; NaN is treated as 0.0; out-of-range values clip to the end bins.
* `Box` → one head per dimension; each value is rescaled from `[-1, 1]` onto
  that dimension's `[low, high]` (bounds must be finite).

`codec.discrete_actions` holds *already-encoded* rows, so tabular / DQN-style
policies that emit a table row go through the same `decode()` as continuous
policies. Tables: `n` rows for `Discrete(n)`; `n_levels` (default 5)
evenly spaced rows for a 1-D `Box`; the full `n_levels ** k` grid (default 3
levels) for a `k`-D `Box` while it has at most `max_table_rows` (4096) rows,
otherwise `2k + 1` axis-aligned rows (zero action, ±1 on each axis).

**Caveat for multi-dimensional `Box` envs (MuJoCo):** `WeightedLinearPolicy`
and `NeuralNetPolicy` clip head 0 to `[-1, 1]` but **threshold heads 1.. to
`{0, 1}`** (the steer/accel/brake convention), so those two policies cannot
express continuous values on heads 1... `cmaes`/`genetic` build on
`WeightedLinearPolicy` and inherit this. Expect to need either a continuous
variant of those heads or SB3-backed policies for `gym_mujoco`. `gym_mujoco`
took the second route: it registers itself via
`register_continuous_action_incompatible("gym_mujoco", ...)` so those policies
fail fast with a pointer to the SB3 ones.

## Writing a new Gymnasium-backed game

1. A table of per-env facts: observation names/scales (or
   `obs_spec_from_box_space` for large spaces), the action space, how a
   terminal step is classified, and the recommended episode length.
2. `adapter.build_game_spec`: build the `ObsSpec` and a `GymActionCodec`
   *before* any env exists (so unsupported ids fail fast), then pass
   `head_names=codec.head_names`, `discrete_actions=codec.discrete_actions`.
3. `env.make_env`: construct `GymnasiumEnv` with a `GymRewardCalculator`.
4. Register the game everywhere a game is registered (see the
   "Adding a new game" walkthrough in `CONTRIBUTING.md`).

`games/gym_classic/` is the reference implementation; `games/gym_mujoco/` is
the second consumer (multi-dim `Box` actions, per-env observation tables with
hand-chosen scales for unbounded dims, a compatibility gate for policies that
cannot express the action space).

## Behaviours worth knowing

* **No episode-length ramp.** `get_episode_time_limit()` returns `None` unless
  `scale_episode_length=True`. Returning a number opts in to the training
  loop's 25 % → 100 % ramp, which breaks champion selection for negative-reward
  envs (a short early episode always scores better).
* **Observation length is checked, not padded.** A mismatch between the
  `ObsSpec` and what Gymnasium returns raises `ValueError`.
* **Memory.** The only growing state is the per-action counter (at most `n`
  keys), cleared in `reset()`.
* **Policy registration.** `cmaes`, `neural_dqn`, `reinforce` and `lstm` are
  registered by the game-agnostic shells in `games/tmnf/policies.py`;
  `games/gym_classic/policies.py::ensure_policies_registered()` imports it.
