# MineRL (Minecraft)

Minecraft RL integration via [MineRL](https://minerl.readthedocs.io/) — a Gymnasium-compatible wrapper around Minecraft's Java server. Phase 1 uses a 3-dim vector observation (compass angle + inventory counts); pixel observations are deferred to Phase 2.

- [Installation](#installation)
- [Running](#running)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Supported environments](#supported-environments)
- [Supported policies](#supported-policies)
- [Known limitations](#known-limitations)

---

## Installation

### Prerequisites

1. **Java 8** (OpenJDK 8 recommended — MineRL's server does not work with Java 9+):
   ```bash
   # Ubuntu / Debian
   sudo apt-get install openjdk-8-jdk
   export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
   ```

2. **MineRL Python package.** Plain `pip install minerl` fails: minerl 0.4.4 is sdist-only, pins `gym<0.20`, and its Gradle build depends on a `MixinGradle` commit that no repository serves any more. Use the recipe below. The source of truth is [`.github/scripts/build_minerl_wheel.sh`](../../.github/scripts/build_minerl_wheel.sh), which the `minerl-smoke` CI job runs (the job caches the built wheel and rebuilds it when the script, Python version or runner image changes, when the cache entry is gone, and once a month on its schedule); if the two differ, follow the script. It is verified only on `ubuntu-latest` in CI; nobody has run it on Windows or macOS.
   ```bash
   pip install "pip<24.1" "setuptools<66" "wheel<0.40"
   pip download minerl==0.4.4 --no-deps --no-binary :all: --no-build-isolation -d /tmp/minerl-src
   echo "8cdaefade9eac20177044cb87c009fe5b539ef7dd74c59f4103a8b161ae19580  /tmp/minerl-src/minerl-0.4.4.tar.gz" | sha256sum -c -
   mkdir /tmp/minerl-x && tar xzf /tmp/minerl-src/minerl-0.4.4.tar.gz -C /tmp/minerl-x
   G=/tmp/minerl-x/minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle
   sed -i "s#com.github.SpongePowered:MixinGradle:dcfaf61#org.spongepowered:mixingradle:0.6-SNAPSHOT#" "$G"
   sed -i "0,/maven { url 'https:\/\/jitpack.io' }/s##maven { url 'https://jitpack.io' }\n        maven { url 'https://repo.spongepowered.org/maven' }#" "$G"
   pip install /tmp/minerl-x/minerl-0.4.4
   ```
   **Supply-chain note:** the patch makes the build fetch `org.spongepowered:mixingradle:0.6-SNAPSHOT` from `repo.spongepowered.org`, a third-party repository. A `-SNAPSHOT` coordinate is mutable and cannot be pinned by hash through Gradle, so that plugin is unpinned (the sdist itself is hash-checked). The build also downloads Minecraft artifacts from other third-party hosts.

3. **Linux, headless use:** `sudo apt-get install xvfb x11-xserver-utils` (see below).

No Minecraft account is required. MineRL ships a bundled Minecraft client under Microsoft's research license.

### Headless Linux (CI / server)

Set the `MINERL_HEADLESS` environment variable so MineRL skips the display requirement:

```bash
export MINERL_HEADLESS=1
```

On Linux install `xvfb` and `x11-xserver-utils` (for `xrandr`; without it the client crashes in LWJGL display init). `MINERL_HEADLESS=1` makes MineRL start Xvfb itself; if it is not set you need a virtual display:
```bash
sudo apt-get install xvfb
Xvfb :1 -screen 0 1024x768x24 &
export DISPLAY=:1
```

---

## Running

```bash
# Default map (MineRLNavigateDense-v0)
python main.py myrun --game minerl --no-interrupt

# Choose a specific MineRL environment
python main.py treechop --game minerl --track MineRLTreechop-v0 --no-interrupt
```

The first run creates `experiments/minerl/<policy>/<map>/<name>/` and copies both master configs in. Edit the experiment-local copies to tune without affecting other runs.

---

## Configuration

| File | Purpose |
|---|---|
| `games/minerl/config/training_params.yaml` | Episode length, policy type, mutation parameters |
| `games/minerl/config/reward_config.yaml` | Native reward scaling, step penalty, finish bonus |

Master configs are copied into `experiments/minerl/<policy>/<map>/<name>/` on first run.

---

## Observation space

Phase 1: compact 3-dim `float32` vector derived from the MineRL obs dict.

| Index | Feature | Scale | Description |
|---|---|---|---|
| 0 | `compass_angle` | 180.0 | Compass bearing to goal in degrees [-180, 180] |
| 1 | `inventory_dirt` | 64.0 | Dirt blocks in inventory [0, 64] |
| 2 | `inventory_log` | 64.0 | Log blocks in inventory [0, 64] |

The env returns raw values; each policy divides them by the scales above, so normalised values are roughly in `[-1, 1]`.

The pixel observation (`pov`, 64×64×3) is available from the underlying MineRL env but is not included in Phase 1. A CNN-based Phase 2 is tracked in issue #215.

---

## Action space

`Discrete(9)`, decoded to a MineRL action dict. Framework policies drive it with one value in `[-1, 1]`, split into nine equal-width bins: row `i` covers `[-1 + 2i/9, -1 + 2(i+1)/9)` (the same rule as the Gymnasium games). The table-based policies emit the bin centres; `ppo` / `a2c` use the `Discrete(9)` space and send the index itself. Rows:

| Index | Label | MineRL keys set |
|---|---|---|
| 0 | `noop` | *(none — all zeros)* |
| 1 | `forward` | `forward=1` |
| 2 | `forward+jump` | `forward=1, jump=1` |
| 3 | `forward+attack` | `forward=1, attack=1` |
| 4 | `attack` | `attack=1` |
| 5 | `left+forward` | `left=1, forward=1` |
| 6 | `right+forward` | `right=1, forward=1` |
| 7 | `back` | `back=1` |
| 8 | `forward+sprint` | `forward=1, sprint=1` |

All keys not listed default to `0` (or `"none"` for craft/equip/place slots).

**Saved models from before issue #682 are refused.** Both the action bins and the observation scaling changed, so an old champion would not behave as trained. Training it again under the same name raises a `ValueError`; use a new experiment name or `--re-initialize`, which moves the old policy, SB3 checkpoint included, to `discarded/` ([details](../../README.md#starting-over---re-initialize)).

---

## Rewards

Reward configuration for MineRL. See `games/minerl/config/reward_config.yaml` for defaults.

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | `1.0` | Multiplier applied to the native MineRL reward signal each step |
| `step_penalty` | `-0.001` | Per-step time cost (encourages faster task completion) |
| `finish_bonus` | `100.0` | One-time bonus when the episode terminates with `terminated=True` (goal reached) |

**Total reward per step:**

```
reward = native_reward * native_reward_scale
       + step_penalty
       + (finish_bonus if terminated else 0)
```

**Tuning notes:**
- `native_reward_scale=0.0` with a large `finish_bonus` trains purely on sparse goal completion.
- Increase `native_reward_scale` (e.g. `2.0–5.0`) to amplify the dense reward signal from `MineRLNavigateDense-v0`.
- Keep `step_penalty` small (`-0.001` to `-0.01`); too large dominates the native signal.

---

## Supported environments

Phase 1 supports MineRL environments that expose the obs keys used by the vector spec. Others may work if they include `compassAngle` and/or `inventory`.

| Environment ID | Goal | Key obs features | Episode length |
|---|---|---|---|
| `MineRLNavigateDense-v0` | Navigate to a target diamond block | `compassAngle`, `inventory.dirt` | 2400 steps (120 s) |
| `MineRLTreechop-v0` | Chop trees and collect logs | `inventory.log` | 8000 steps (400 s) |

Set the environment with `map_name` in `training_params.yaml` or via `--track`:

```bash
python main.py treechop --game minerl --track MineRLTreechop-v0
```

---

## Supported policies

The policies below can all reach all nine actions. That is checked against a stand-in env with random weights and observations (`tests/test_minerl_actions.py`), not against MineRL itself, and says nothing about how well they learn.

| Policy | Recommended? | Notes |
|---|---|---|
| `genetic` | ✓ default | Population evolutionary search; the master config turns `bias_term` on |
| `cmaes` | ✓ | CMA-ES over linear policy weights; auto-adapts step size. Set `bias_term: true` |
| `hill_climbing` | ✓ | Fastest sanity check. Set `bias_term: true` |
| `neural_net` | ✓ | MLP with mutate-and-keep; good for non-linear features |
| `epsilon_greedy` | ✓ | Tabular Q-learning; practical for coarse binnings |
| `ucb_q` | ✓ | UCB1 online Q-learning; no ε schedule to tune |
| `neural_dqn` | ✓ | Deep Q-network with replay buffer; most sample-efficient |
| `reinforce` | ✓ | Monte Carlo policy gradient |
| `ppo` / `a2c` | ✓ | SB3 on-policy gradient (requires `poetry install --with deep_rl`) |
| `lstm` | ○ | Useful if partial observability matters. At the default `initial_sigma: 0.05` the first generations stay within rows 2-7; use about `0.3` |
| `alphazero_mcts` | ✗ | Gated off — MineRL binds to a JVM subprocess and is not cloneable |

**Linear and MLP policies** pick a row by the size of one number, so neighbouring rows are the easiest to switch between; the row order has no meaning in the game. The table-based policies and `ppo` / `a2c` score each action separately.

**`bias_term`** (`hill_climbing`, `genetic`, `cmaes`): without it a linear policy outputs exactly 0 (row 4, `attack`) whenever every observation is zero, which is the case at the start of Treechop until a log is collected. A weights file saved with one setting cannot be loaded with the other.

---

## Known limitations

- **No camera actions.** None of the nine actions turns the view; the agent can only walk, strafe, jump and attack along its starting heading.
- **Phase 1 is vector obs only.** The `pov` pixel observation is not included; a CNN policy is needed for pixel-based training and is tracked in issue #215 (Phase 2).
- **Java 8 required.** MineRL's bundled Minecraft server does not run under Java 9+.
- **Slow startup.** The first `env.reset()` in an episode takes several seconds as the Java server launches; subsequent steps are much faster.
- **No Gymnasium render support.** `render_mode="human"` / `render_mode="rgb_array"` are not forwarded to the inner MineRL env in Phase 1.
- **Legacy `gym` dependency.** `minerl` 0.4.x is sdist-only, pins `gym<0.20`, and builds its Malmo/Minecraft client with Gradle on install. On modern pip you may need `pip install "pip<24.1" "setuptools<66" "wheel<0.40"` first. Its environments register in legacy `gym`, not Gymnasium; `MineRLEnv` falls back to it automatically. The `minerl-smoke` CI job (`.github/workflows/integration-tests.yml`) installs a cached minerl wheel and builds it from the sdist (pinned by version and sha256, after patching the Gradle build) only when it has none: on a cache miss, or when a rebuild is forced. The workflow also runs on `main` on Mondays and Thursdays so the cache is not evicted (GitHub drops one unused for 7 days); the run on the first Monday of a month, or a manual run with `rebuild_minerl_wheel`, ignores the cached wheel to check that the recipe still works from scratch. About the patch: the pinned `MixinGradle` commit is no longer served, so CI points it at `org.spongepowered:mixingradle:0.6-SNAPSHOT` from `repo.spongepowered.org`. That is a mutable third-party `-SNAPSHOT` that Gradle cannot pin by hash, which is why the job runs with read-only permissions, no persisted checkout credentials and no secrets. With `MINERL_HEADLESS=1` MineRL wraps the client in `xvfb-run` itself, but the client needs `xrandr` (`x11-xserver-utils`) as well: without it LWJGL's display initialisation fails with `ExceptionInInitializerError` / `ArrayIndexOutOfBoundsException: 0`.
- **Inner step ceiling.** minerl registers Navigate with `max_episode_steps=6000`; a legacy `TimeLimit` timeout is reported as `truncated` (no finish bonus), and `in_game_episode_s` above 300 s (6000 steps at 20 fps) is therefore cut short by the inner env.
