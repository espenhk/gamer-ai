# Atari

Atari 2600 integration via [ale-py](https://github.com/Farama-Foundation/Arcade-Learning-Environment) + Gymnasium. No separate game binary is needed; ale-py ships the (MIT-licensed) ROMs as Python wheels.

- [Installation](#installation)
- [Running](#running)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Example commands](#example-commands)
- [Supported policies](#supported-policies)
- [Licensing note](#licensing-note)

---

## Installation

### Python dependencies

Install ale-py (also pulls in the Atari ROM data):

```bash
pip install ale-py
# or, via the optional Poetry group:
poetry install --with atari
```

`ale-py` registers the `ALE/<Game>-v5` envs with Gymnasium on import; no extra `register_envs` call is needed at the call site.

---

## Running

No external process required. Gymnasium / ALE manages the emulator lifecycle in-process.

```bash
python main.py smoke --game atari --no-interrupt
```

Add `--render` to open a human-visible game window and watch the agent play in real time (slows training to ~60 fps):

```bash
python main.py smoke --game atari --render --no-interrupt
```

By default the integration runs `Pong-v5`. Override with the `map_name` config key or the CLI `--track` flag:

```bash
python main.py breakout_run --game atari --track Breakout-v5 --no-interrupt
```

The first run creates `experiments/atari/<policy>/<map>/<name>/` and copies both master configs in. Edit the experiment-local copies to tune without affecting other runs.

---

## Configuration

| File | Purpose |
|---|---|
| `games/atari/config/training_params.yaml` | Episode settings, policy type, hyperparams |
| `games/atari/config/reward_config.yaml` | Reward shaping |

Key training params:

| Key | Default | Notes |
|---|---|---|
| `map_name` | `Pong-v5` | Any ALE-registered game id; accepts either `"Pong-v5"` or `"ALE/Pong-v5"`. |
| `in_game_episode_s` | `60.0` | Wall-clock seconds (~`* 60` env steps at 60 fps) before truncation. |
| `n_sims` | `100` | Greedy iterations / generations. |
| `policy_type` | `genetic` | Any framework policy (see table below). |

---

## Observation space

128-byte console RAM, exposed by ALE in `obs_type="ram"` mode. Each byte is presented as a separate float32 feature (`ram_000`–`ram_127`), scaled by 255.0 so normalised values land in `[0, 1]`.

| Feature | Scale | Description |
|---|---|---|
| `ram_000`–`ram_127` | 255.0 | Atari 2600 console RAM byte (0–255) |

**`hill_climbing`, `neural_net`, `genetic`, `cmaes` and `lstm` observe each byte relative to its value at reset.** `ram_i` is the byte minus the byte the episode started with (-255 to 255), so normalised values land in `[-1, 1]` and the first observation of an episode is all zeros. Names and scales are unchanged. The other policies see the raw bytes. See [Action space](#action-space) for why.

Using RAM rather than raw pixels keeps the observation a fixed-size flat vector, which means every framework flat-observation policy works out of the box.

Pixel-based observations and CNN policies are deferred to a follow-up (see issue #217's "factor `SC2CNNPolicy` into a game-agnostic `framework/cnn_policy.py`" pre-req).

---

## Action space

The integration accepts a 1-D action vector and maps `action[0]` to the game's legal ALE `Discrete(N)` action set (N varies per game; 18 is the maximum). Which of three forms applies depends on `policy_type`:

* **One output per action** (`hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm`): the policy has N outputs and sends the action of the highest one ([score head](../../docs/framework/policies.md#score-head-one-output-per-action)). Linear weights are `action_0_weights` to `action_<N-1>_weights`.
* **Action bins** (`ppo`, and the unlisted `a2c`, `sac`, `td3`, `recurrent_ppo`): `[-1, 1]` is split into `N` equal-width bins, so row `i` covers `[-1 + 2i/N, -1 + 2(i+1)/N)` and exactly `1.0` is the last action. It is the rule of `GymActionCodec`, as for the Gymnasium games.
* **Table rows** (`epsilon_greedy`, `ucb_q`, `neural_dqn`, `reinforce`, `qr_dqn`): the policy picks a row of `DISCRETE_ACTIONS = [[0], [1], …, [17]]`, which is the action index. Rows the game does not have (e.g. 6–17 on `Pong-v5`) are `NOOP` (0).

**One-output-per-action policies see centred RAM.** Each byte is observed as its value minus its value at reset (so `[-1, 1]` after scaling). Most RAM bytes hardly change within an episode; left as they are, they act as a fixed offset that decides which output is highest. The first step of an episode therefore observes all zeros (action 0 unless `bias_term` is on).

The number of weights grows with the action set: 128 per action (Pong 768, Seaquest 2304, plus one per action with `bias_term`). `cmaes` with its full covariance gets slow at 18 actions; set `covariance: diagonal` there. `proportional_pedals` does not apply and is refused.

### Saved runs from before issues #688 and #699

| Saved run's `policy_type` | What happens now |
|---|---|
| `hill_climbing`, `neural_net`, `genetic`, `cmaes`, `lstm` | **Refused** with a `ValueError` before the game starts: on resume, `--eval` and `warm_start_from`. The weights have another shape since #699. Use a new experiment name, or `--re-initialize`, which moves the old policy to `discarded/`. |
| `ppo`, `a2c`, `sac`, `td3`, `recurrent_ppo` | Runs from after #688 load as before. Older ones are **refused** the same way (a value of exactly `1.0` was sent as action 1). |
| `epsilon_greedy`, `ucb_q`, `neural_dqn`, `reinforce`, `qr_dqn` | Loads and behaves as before. |

Scores of refused policies are **not comparable** with scores from after the change.

---

## Rewards

Configured in `games/atari/config/reward_config.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `native_reward_scale` | 1.0 | Multiplier applied to the raw per-step ALE score delta. The native signal is game-specific — in Pong it is +1 for a point scored and −1 for a point conceded; in Breakout it is the brick-break score. |
| `clip_sign` | `false` | When `true`, clips the per-step reward to {−1, 0, +1} before applying `native_reward_scale`. This is the DQN-paper convention for stabilising training across games with wildly different score magnitudes. |
| `step_penalty` | 0.0 | Flat per-step cost added to the (optionally clipped, scaled) native reward. Disabled by default — the native signal already provides temporal pressure in most Atari games. |

---

## Example commands

### Single experiment

```bash
python main.py pong_genetic --game atari --track Pong-v5
```

Results saved to `experiments/atari/genetic/Pong-v5/pong_genetic/results/`.

### Watch the champion play (eval mode)

Load the saved policy and watch the agent play rendered in real time — no weight updates. DQN and Q-table champions play greedily (epsilon 0, no UCB bonus), whatever `epsilon` they were saved with; `reinforce` champions still sample. The header's `Actions:` line says which.

Q-table policies (`epsilon_greedy`, `ucb_q`) form a state by binning each RAM byte: with the default `n_bins: 4`, whether it is below 128 or not ([How states are formed](../../docs/policies/hyperparameters.md#how-states-are-formed)). 5,000 steps of random play gave 210 states on `Breakout-v5`, 226 on `Pong-v5` and about 2,200 on `SpaceInvaders-v5`. A state that training never visited plays action 0 (NOOP); how often that happens depends on the game, `n_bins` and the amount of training. Q-tables saved before this binning are refused. The `Unseen states:` line after the results gives the share of such steps. Greedy play can also stall: in Breakout a champion whose row never picks FIRE after a lost ball waits until the episode's step limit.

```bash
python main.py pong_genetic --game atari --eval
python main.py pong_genetic --game atari --eval --num-episodes 5
python main.py pong_ppo --game atari --eval --eval-model best               # SB3: final (default) or best
python main.py experiments/atari/neural_dqn/Pong-v5/<name> --game atari --eval   # by directory
```

The name or directory may be of any `policy_type` (see "Naming an experiment" in the root README).

- **Which saved file.** SB3 policies (`ppo`, `a2c`, `qr_dqn`, ...) load the `final` model (the last resume checkpoint) or, with `--eval-model best`, the one saved at the best training episode; their actions are deterministic. The others load their champion; `cmaes` also takes `--eval-model mean`. With no saved file, `--eval` exits and says so.
- **Episodes** (default 1) are played on the fixed held-out seeds that `car_racing` and the Gymnasium games use, so a second run repeats the first (`reinforce` still samples its actions, from a generator that `--eval` seeds) and two experiments play the same games. A training `policy_params.seed` in that range (1,000,000,000 to 1,000,009,999) is rejected, by training, resuming and `--eval`.
- **Output:** the printed score is the un-clipped native game score, and `results/eval_<final|best|champion|mean>.json` (or `--eval-output PATH`) holds the per-episode rows and `settings` (game and episode step cap). Pair two with `python -m framework.compare_eval a/results/eval_final.json b/results/eval_final.json` ([paired comparison](../../docs/analytics.md#paired-comparison-frameworkcompare_eval)); it needs at least 2 episodes. Nothing else in the experiment is written, and an interrupted evaluation writes no file.

### Grid search

A ready-made DQN template is included:

```bash
python grid_search.py games/atari/config/gs_neural_dqn_template.yaml --game atari
```

The template sweeps `learning_rate × epsilon_decay_steps` (6 combos) on
`Pong-v5` using the DQN-paper conventions (reward clipping, double Q-targets,
Huber loss).  See the file header for tuning notes and second-pass ablation
suggestions.

---

## Supported policies

All flat-observation framework policies work on Atari. Set `policy_type` in `games/atari/config/training_params.yaml`.

| `policy_type` | Algorithm | [Action choice](#action-space) |
|---|---|---|
| `hill_climbing` | Mutate-and-keep linear policy | one output per action |
| `neural_net` | MLP mutate-and-keep | one output per action |
| `genetic` | Population of WeightedLinearPolicy, evolutionary | one output per action |
| `cmaes` | (μ/μ_w, λ)-CMA-ES over flat weight vector | one output per action |
| `epsilon_greedy` | Tabular Q-learning | table row |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) | table row |
| `neural_dqn` | Deep Q-network | table row |
| `reinforce` | Monte Carlo policy gradient | table row |
| `lstm` | LSTM + isotropic ES | one output per action |
| `ppo` | On-policy actor-critic | action bins |

Each listed policy can reach every action of a 4-, 6- and 18-action game (`tests/test_atari_actions.py`); that says nothing about how well it learns.

---

## Licensing note

`ale-py` itself is Apache 2.0. The Atari 2600 ROMs it bundles were [released under the MIT license in 2022](https://github.com/Farama-Foundation/Arcade-Learning-Environment#license), so no separate ROM download is required.

stable-retro (NES / SNES / Genesis / N64 ROMs) is **not** wired up by this integration — those ROMs are still copyright-encumbered and would require the user to legally own each title.

## Analytics

`ATARI_ANALYTICS` ranks by best episode return. Returns are the **un-clipped native game score**: the env reports it as `info["episode_native_return"]` on the terminal step (a single float, reset each episode), stored as the scalar `game_extras["native_return"]` (kept by `slim()`, so grid summaries rank by it too). Both the framework loops and the SB3 loop (`ppo`, `sac`, ...) record it. Data saved before this existed, or a run that did not record it, falls back to the shaped reward. Plots: `atari_episode_returns.png` (with best-so-far), `atari_episode_lengths.png`, `atari_action_histogram.png`.
