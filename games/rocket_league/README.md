# Rocket League — gamer-ai integration

Single-agent reinforcement learning for Rocket League via
[RLGym](https://rlgym.org/) **1.2.0**.

**This integration has not been run against the game.** It follows the RLGym
1.2.0 source and is tested on a fake of it; see
[Not verified against the game](#not-verified-against-the-game).

---

## Requirements

| Component | Notes |
|---|---|
| **Rocket League** | Paid commercial game — must own on Steam or Epic Games. Windows only. |
| **Bakkesmod** | Free mod for Rocket League — required for RLGym. Download from [bakkesmod.com](https://www.bakkesmod.com/). |
| **RLGym plugin** | Ships with the RLGym 1.2.0 package. |
| **Python package** | `rlgym==1.2.0`. RLGym 2.x has no `rlgym.make` and does not work here. |

> **Platform:** Windows only (Rocket League binary). RLGym can be coordinated
> from any OS via the `distributed/` infra, but the game process must run on
> Windows.

---

## Quick install

1. Own and install Rocket League on Steam or Epic Games.
2. Install Bakkesmod ([bakkesmod.com](https://www.bakkesmod.com/)).
3. Install RLGym, with Bakkesmod already installed (these steps are read from
   the 1.2.0 package, not run). 1.2.0 pins `pywin32==228`, which has no build for
   Python 3.11 or newer (this project needs 3.11+), so install its dependencies
   yourself and then RLGym without them. It is a source package whose installer
   imports `pkg_resources`, which setuptools 81+ may not ship:
   ```bash
   pip install "gym>=0.17" pywin32 pywinauto psutil "setuptools<81" wheel
   pip install --no-deps --no-build-isolation rlgym==1.2.0
   ```
   The installer copies its plugin `RLGym.dll` into Bakkesmod and fails with
   `Plugin installation failed` if it cannot, for example without Bakkesmod.
4. Run a short experiment:
   ```bash
   python main.py myrun --game rocket_league --no-interrupt
   ```

---

## Running

```bash
# Single experiment (default config)
python main.py myrun --game rocket_league --no-interrupt

# Grid search (genetic template)
python grid_search.py games/rocket_league/config/gs_genetic_template.yaml --game rocket_league
```

Available Rocket League grid-search templates:

- `games/rocket_league/config/gs_hill_climbing_template.yaml`
- `games/rocket_league/config/gs_neural_net_template.yaml`
- `games/rocket_league/config/gs_epsilon_greedy_template.yaml`
- `games/rocket_league/config/gs_mcts_template.yaml`
- `games/rocket_league/config/gs_genetic_template.yaml`

The first run creates `experiments/rocket_league/<policy>/<track>/<name>/` and
copies both master configs in.  Edit the experiment-local copies to tune
without affecting other runs.

---

## Observation space (142 floats, float32)

Built by `games/rocket_league/obs_builder.py`: raw values (Unreal units, UU/s,
rad/s), which the policy divides by the spec's scales once. The match has one
car and no opponents, so the **Friendly**, **Opponent** and **Relative opponent
1** features are always 0.

| Index range | Group | Description |
|---|---|---|
| 0–17  | **Self car** | pos x/y/z, vel x/y/z, ang\_vel x/y/z, forward x/y/z, up x/y/z, on\_ground, has\_flip, boost\_amount |
| 18–26 | **Ball** | pos x/y/z, vel x/y/z, ang\_vel x/y/z |
| 27–44 | **Friendly 1** | same layout as self car |
| 45–62 | **Friendly 2** | same layout as self car |
| 63–80 | **Opponent 1** | same layout as self car |
| 81–98 | **Opponent 2** | same layout as self car |
| 99–116 | **Opponent 3** | same layout as self car |
| 117–119 | **Relative ball position** | ball\_pos − car\_pos |
| 120–122 | **Relative ball velocity** | ball\_vel − car\_vel |
| 123    | `dist_to_ball` | Euclidean distance from car to ball |
| 124    | `vel_towards_ball` | Signed velocity component towards ball |
| 125–128 | **Goal distances** | Ball/car to opponent/own goal |
| 129–131 | **Relative opponent 1 pos** | opp1\_pos − car\_pos |
| 132–141 | **Boost pads** | Binary availability of the 10 pads nearest the car, nearest first |

See `games/rocket_league/obs_spec.py` for the full spec with normalisation
scales.

---

## Action space

`Box([-1,-1,-1,-1,-1, 0, 0, 0], [1,1,1,1,1,1,1,1], shape=(8,), dtype=float32)`

| Index | Name | Range | Notes |
|---|---|---|---|
| 0 | `throttle`  | [−1, 1] | Forward (+) / reverse (−) |
| 1 | `steer`     | [−1, 1] | Left (−) / right (+) |
| 2 | `pitch`     | [−1, 1] | Nose down (−) / up (+); aerial control |
| 3 | `yaw`       | [−1, 1] | Air-only rotation |
| 4 | `roll`      | [−1, 1] | Barrel-roll; aerial only |
| 5 | `jump`      | [0, 1]  | Jump button; thresholded at 0.5 → bool |
| 6 | `boost`     | [0, 1]  | Boost button; thresholded at 0.5 → bool |
| 7 | `handbrake` | [0, 1]  | Powerslide; thresholded at 0.5 → bool |

### How policies drive it

`hill_climbing`, `neural_net`, `genetic` and `cmaes` give a value in `[-1, 1]` on their first output and only `[0, 1]` on the others, so they have 12 heads: `throttle`, then a positive and a negative head for `steer` (`steer_right`, `steer_left`), `pitch` (`pitch_up`, `pitch_down`), `yaw` (`yaw_right`, `yaw_left`) and `roll` (`roll_right`, `roll_left`), then `jump`, `boost`, `handbrake`. The env computes each signed control as positive minus negative, and presses a button when its head is above 0.5. With `proportional_pedals: true` (the master config and the linear grid templates) the four paired controls are continuous; without it, and always for `neural_net`, they are −1, 0 or 1.

`epsilon_greedy`, `ucb_q`, `neural_dqn` and `reinforce` pick one of 21 rows of `DISCRETE_ACTIONS` (rows 15-20 cover pitch, yaw and roll).

**Saved models from before issues #682 and #690 are refused.** The heads, the table and the observation changed, so training an old experiment again raises a `ValueError`; use a new experiment name or `--re-initialize`, which moves the old policy to `discarded/` ([details](../../README.md#starting-over---re-initialize)).

---

## Supported policies

Set `policy_type` in `games/rocket_league/config/training_params.yaml`. `tests/test_readme_policies.py` checks that every row can be constructed.
None of them has been checked against the running game by that test.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `hill_climbing` | Mutate-and-keep linear policy | Set `proportional_pedals: true` for continuous steering |
| `neural_net` | MLP mutate-and-keep | Steer, pitch, yaw and roll are −1, 0 or 1 |
| `genetic` | Population of linear policies, evolutionary | Master-config default, with continuous steering |
| `cmaes` | CMA-ES over the linear policy's weights | Set `proportional_pedals: true` for continuous steering |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy | Picks rows of the discrete action table |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) | Picks rows of the discrete action table |
| `neural_dqn` | Deep Q-network | Picks rows of the discrete action table |
| `reinforce` | Monte Carlo policy gradient | Picks rows of the discrete action table |

Every listed policy can use both directions of each signed control and both states of each button
(`tests/test_rocket_league_actions.py`, against a stand-in env). `lstm` has three fixed outputs and is
rejected for this game; `alphazero_mcts` is rejected because the env cannot be cloned.

---

## Rewards

Configured in `games/rocket_league/config/reward_config.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `vel_to_ball_weight` | 0.01 | Dense reward proportional to the agent's velocity component directed toward the ball each step. Provides continuous shaping to encourage ball-chasing even before contact occurs. |
| `boost_weight` | 0.0 | Per-step bonus while boost is active. Set to a small negative value (e.g. `−0.002`) to penalise boost spam; leave at 0.0 to ignore boost usage in the reward. |
| `touch_bonus` | 1.0 | Sparse one-time bonus the first time the car makes contact with the ball in an episode. Helps bootstrap ball-touching behaviour before the agent discovers how to score. |
| `goal_weight` | 10.0 | Sparse reward added when the agent scores a goal. Should be large relative to shaping terms so the agent ultimately optimises for scoring, not just chasing. |
| `concede_penalty` | 5.0 | Sparse penalty subtracted when an opponent scores. Asymmetric with `goal_weight` by design — conceding is bad but losing is not as catastrophic as scoring is good. |
| `step_penalty` | −0.001 | Flat per-step time cost. Encourages efficient play and discourages passive waiting. |

**Tuning order:** Enable `vel_to_ball_weight` and `touch_bonus` first to establish basic ball-chasing, then add `goal_weight` once the agent reliably makes contact. Use a negative `boost_weight` to discourage boost spam early in training, then relax it once the agent understands boost management.

---

## Training config

### `games/rocket_league/config/training_params.yaml`

| Parameter | Default | Description |
|---|---|---|
| `in_game_episode_s` | `300.0` | 5 minutes of game time per episode; a goal ends it sooner. |
| `tick_skip` | `8` | Physics frames per `step()` call; 8 ≈ 15 Hz. |
| `n_sims` | `100` | Greedy generations for genetic/CMA-ES. |
| `policy_type` | `genetic` | See [Supported policies](#supported-policies). |

---

## One car

RLGym is started with `team_size=1, spawn_opponents=False`: the framework drives
a single agent. In RLGym 1.x every car in the match is controlled through the
API (there are no built-in bot opponents), so a match with more cars would need
a policy for each of them. `goal_conceded` can therefore only be an own goal.

---

## Not verified against the game

- Whether RLGym 1.2.0 installs and runs on Python 3.11+ with newer `pywin32` and
  `gym`, and with the current Rocket League and Bakkesmod (Easy Anti-Cheat has
  to be off for Bakkesmod).
- **Pitch and yaw order.** The env sends `throttle, steer, pitch, yaw, roll`.
  The docstring of RLGym 1.2.0's `ActionParser` says `throttle, steer, yaw,
  pitch, roll`. Check in the game that action 2 pitches the car.
- The launcher: `rlgym.make` defaults to the Epic Games version; a Steam install
  may need its `launch_preference`.
- Units and axes of the game state as sent by the plugin, and that goals show up
  in `blue_score` / `orange_score`.
- `game_speed` is left at RLGym's default of 100.

---

## License

RLGym is open-source (Apache 2.0).  Rocket League itself is a commercial
product — you must own a valid copy.  `gamer-ai` does not bundle or
distribute any Rocket League assets.

## Analytics

`ROCKET_LEAGUE_ANALYTICS` makes **win rate** the headline (an episode ends on the first goal, so `termination_reason` is the result) and turns the racing throttle/path/finish-time panels off. The report adds a goals scored / conceded / draw table and the plots `rl_match_results.png`, `rl_ball_touches.png`, `rl_boost_usage.png`, `rl_ball_pursuit.png` and `rl_position_heatmap.png`. The heatmap reads a fixed 10x8 per-episode car-position occupancy grid (`episode_xy_hist`, 80 ints, reset every episode, emitted only on the terminal step).

The heatmap and the boost / distance averages have not been checked on real game data.
