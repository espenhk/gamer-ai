# ViZDoom

Doom-based pixel-observation integration via [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) (MIT). It is the framework's first non-SC2 game whose observation is an image, and exists to exercise the game-agnostic CNN policy path (`cnn_discrete` in `framework/cnn_policy.py`). ViZDoom runs headless in-process (no window, no separate binary) and ships freedoom-based scenarios such as `basic`.

- [Installation](#installation)
- [Running](#running)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Supported policies](#supported-policies)
- [Memory bounds](#memory-bounds)

---

## Installation

```bash
pip install vizdoom
# or, via the optional Poetry group:
poetry install --with vizdoom
```

Linux wheels need no X server; the env disables the window and console.

---

## Running

```bash
python main.py smoke --game vizdoom --no-interrupt
python main.py my_run --game vizdoom --track defend_the_center --no-interrupt
python grid_search.py games/vizdoom/config/gs_cnn_discrete_template.yaml --game vizdoom
```

The first run creates `experiments/vizdoom/<policy>/<scenario>/<name>/` and copies both master configs in. For a quick smoke test lower `n_sims` and `policy_params.population_size` in the experiment-local `training_params.yaml` (the master default is ~50 generations × 10 individuals, a few minutes on CPU — the CNN is pure numpy).

---

## Configuration

| File | Purpose |
|---|---|
| `games/vizdoom/config/training_params.yaml` | Scenario, frame / action settings, policy and hyperparams |
| `games/vizdoom/config/reward_config.yaml` | Reward shaping |
| `games/vizdoom/config/gs_cnn_discrete_template.yaml` | Grid-search template |

| Key | Default | Notes |
|---|---|---|
| `map_name` | `basic` | Bundled scenario name (`basic`, `defend_the_center`, `health_gathering`, …) or a path to a `.cfg`. Override with `--track`. |
| `in_game_episode_s` | `10.0` | In-game seconds per episode (Doom runs 35 tics/s). Converted to env steps as `seconds * 35 / frame_skip`. The scenario's own `episode_timeout` can end an episode earlier (reported as truncation). |
| `frame_skip` | `4` | Tics advanced per env step. |
| `frame_width` / `frame_height` | `64` / `48` | Downsampled frame size (nearest-neighbour from the 160×120 grayscale render; must not exceed 160×120). |
| `frame_stack` | `4` | Number of most-recent frames stacked as CNN input channels. |
| `action_mode` | `combinations` | `combinations` = every button subset (`2^n` actions, max 8 buttons); `single` = no-op + each button alone. |
| `n_sims` | `50` | Generations. |
| `policy_type` | `cnn_discrete` | Only `cnn_discrete` is supported (see below). |

---

## Observation space

A dict `{"flat": float32 (1 + n_vars,), "spatial": float32 (frame_stack, H, W)}`:

- `spatial` — the last `frame_stack` grayscale frames in `[0, 1]`, oldest first. On `reset` the stack is filled with copies of the first frame. After the terminal step the newest frame is all zeros (ViZDoom has no state then).
- `flat` — described by the scenario-dependent `ObsSpec` from `games/vizdoom/obs_spec.py::build_obs_spec`:

| Feature | Scale | Description |
|---|---|---|
| `time_frac` | 1.0 | Fraction of the episode step budget elapsed, `[0, 1]` |
| `<game_variable>` (one per `available_game_variables` entry, e.g. `ammo2` for `basic`) | 100.0 | Raw ViZDoom game variable |

---

## Action space

Each scenario's configured buttons (`basic`: `MOVE_LEFT`, `MOVE_RIGHT`, `ATTACK`) become a `Discrete(N)` table of button combinations (`basic`, default mode: 8 rows, row 0 = no-op). As with Atari, the framework-facing action is a one-element float row holding the table index (`discrete_actions` is `arange(N).reshape(-1, 1)`); `VizDoomEnv` maps it to the 0/1 button vector. Out-of-range indices act as no-op. Per-episode action usage is reported through `info["episode_action_counts"]` / `info["episode_action_name_map"]` (e.g. `move_left+attack`).

---

## Rewards

Native ViZDoom reward is the scenario's own per-step shaping (`basic`: +101 kill, −5 per shot, −1 per living tic, summed over the `frame_skip` tics of a step).

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | `1.0` | Multiplier on the native per-step scenario reward. |
| `clip_sign` | `false` | Clip the scaled native reward to `{-1, 0, +1}` (DQN-style); step penalty and bonuses are added after clipping. |
| `step_penalty` | `0.0` | Flat per-env-step cost added every step (discourages stalling). |
| `terminal_bonus` | `0.0` | One-time bonus when the scenario ends the episode with the player alive and not by timeout (e.g. the monster was killed). |
| `death_penalty` | `0.0` | One-time penalty (use a negative number) when the episode ends with the player dead. |

Scenario timeouts and the framework step cap are *truncations* (`timed_out=True`) and receive neither bonus nor penalty.

---

## Supported policies

Observations are pixel dicts, so only the framework CNN policy is supported; any other `policy_type` fails fast in the adapter with a hint.

| `policy_type` | Notes |
|---|---|
| `cnn_discrete` | Two conv layers + adaptive pool + FC trunk (pure numpy) with an argmax head over the button-combination table; isotropic ES (1/5-rule σ). `policy_params`: `population_size`, `initial_sigma`, `eval_episodes`, `conv1_out`, `conv2_out`, `pool_h`, `pool_w`, `kernel`, `fc_dim`. The adapter injects the channel count (`frame_stack`) automatically. |

The Box-action `cnn` policy (tanh head) is not meaningful for this Discrete-action game.

---

## Memory bounds

Frame history is a `collections.deque(maxlen=frame_stack)` of downsampled `uint8` frames, refilled on every `reset`; per-episode action counters are reset on `reset` and bounded by the action-table size. No per-step observation history is retained by the env across steps or episodes.
