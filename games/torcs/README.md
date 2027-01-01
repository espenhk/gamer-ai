# TORCS

TORCS (The Open Racing Car Simulator) integration for the tmnf-ai reinforcement learning framework.

- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [TORCS binary](#torcs-binary)
  - [Python dependencies](#python-dependencies)
- [Running TORCS](#running-torcs)
- [Configuration](#configuration)
- [Observation space](#observation-space)
- [Action space](#action-space)
- [Rewards](#rewards)
- [Example commands](#example-commands)
  - [Single experiment](#single-experiment)
  - [Grid search](#grid-search)
- [Supported policies](#supported-policies)

---

## Installation

### Prerequisites

- Linux (preferred) or Windows with MSYS2
- Python 3.11+, Poetry

**Not verified against TORCS.** The integration has only been read against the
published [`gym_torcs`](https://github.com/ugo-nama-kun/gym_torcs) source and
tested on a fake of it; the install steps below are taken from that source.

### TORCS binary

`gym_torcs` needs a TORCS with the SCR server; its README asks for the patched
`vtorcs-RL-color` build that ships in its repository.

### Python dependencies

`gym_torcs` is not on PyPI and has no `setup.py`, so put a clone on
`PYTHONPATH`. It also imports the old `gym` package, and presses through the
TORCS menus with `xte` (package `xautomation`, needs an X display):

```bash
git clone https://github.com/ugo-nama-kun/gym_torcs
pip install gym
sudo apt install xautomation
export PYTHONPATH="$PWD/gym_torcs:$PYTHONPATH"
cp gym_torcs/autostart.sh /path/to/gamer-ai/   # run as `sh autostart.sh` from the working directory
```

Then install the rest of the project dependencies from the repo root:

```bash
poetry install
```

---

## Running TORCS

`gym_torcs` starts `torcs` itself (and kills any running one) when the
environment is created and again at every reset. Set the race up once in the
TORCS GUI first (*Race -> Practice -> Configure Race*), then train from the
directory that holds `autostart.sh`.

---

## Configuration

| File | Purpose |
|---|---|
| `games/torcs/config/training_params.yaml` | Episode length, policy type, hyperparams |
| `games/torcs/config/reward_config.yaml` | Reward weights |
| `games/torcs/config/grid_search_template.yaml` | Grid search starting point |

---

## Observation space

19 features. The env returns them in raw units, read from the SCR sensor message
(`gym_torcs`' `client.S.d`); the policy divides each by its scale, once.

| Feature | Scale | Description |
|---|---|---|
| `speed_ms` | 50.0 | Vehicle speed in m/s (longitudinal) |
| `lateral_offset_m` | 5.0 | Metres from track centre (positive is left) |
| `yaw_error_rad` | π | Track heading minus car heading |
| `track_progress` | 1.0 | Fraction of lap completed [0, 1] |
| `rpm` | 10000.0 | Engine RPM |
| `wheel_0_spin`–`wheel_3_spin` | 200.0 | Wheel spin velocities (rad/s): front right, front left, rear right, rear left |
| `track_edge_0`–`track_edge_8` | 200.0 | Track edge distances (m) at −45, −7, −1.7, −0.5, 0, 0.5, 1.7, 7, 45 degrees |
| `track_position` | 1.0 | Normalised track position [−1, 1] |

`track_progress` is always 0: the SCR protocol has no track-length sensor. So
`progress_weight`, `finish_bonus` and `finish_time_weight` never apply, and an
episode ends by leaving the track, by `gym_torcs`' own checks (running backwards,
or too slow after 500 steps) or by the time limit. `gym_torcs` also keeps the car
in first gear.

**Saved models from before issue #689 are refused.** The policy then saw
`speed_ms` and the track edges scaled twice and `lateral_offset_m`,
`yaw_error_rad` and `track_position` stuck at 0, so training an old experiment
again raises a `ValueError`; use a new experiment name or `--re-initialize`,
which moves the old policy to `discarded/`
([details](../../README.md#starting-over---re-initialize)).

---

## Action space

Continuous: `Box([-1, 0, 0], [1, 1, 1], shape=(3,))`

| Output | Range | Effect |
|---|---|---|
| `steer` | [−1, 1] | Full right (−1) to full left (+1) |
| `accel` | [0, 1] | Throttle |
| `brake` | [0, 1] | Braking force; `accel` and `brake` are netted, and one of the two is sent |

Discrete policies use a 25-cell grid: {full brake, half brake, coast, half accel, full accel} × {full right, half right, straight, half left, full left}.

---

## Rewards

Configured in `games/torcs/config/reward_config.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `progress_weight` | 10.0 | Multiplied by the lap-progress delta each step. Primary signal — driving further is always beneficial. |
| `centerline_weight` | −0.5 | Coefficient of the centerline penalty: `centerline_weight × |lateral_offset_m|^centerline_exp`. Negative — larger offsets cost more reward. |
| `centerline_exp` | 2.0 | Exponent for the centerline penalty. 2.0 = quadratic — small offsets are tolerated, large ones punished heavily. |
| `speed_weight` | 0.05 | Per-step bonus proportional to vehicle speed. Small enough to act as a tie-breaker rather than the primary signal. |
| `step_penalty` | −0.01 | Flat per-step time cost. Discourages looping or spinning in place. |
| `finish_bonus` | 100.0 | One-time reward for completing the lap. |
| `finish_time_weight` | −0.1 | Multiplied by `(elapsed_s − par_time_s)`. Negative means being slower than par costs reward; faster earns a bonus. |
| `par_time_s` | 120.0 | Reference lap time in seconds used by `finish_time_weight`. |
| `accel_bonus` | 0.5 | Flat bonus per step when the throttle is pressed. Discourages coasting. |
| `crash_threshold_m` | 8.0 | Episode terminates when `|lateral_offset_m|` exceeds this value. TORCS tracks are narrower than TMNF, so this is lower than the 25.0 used by most other games. |

---

## Example commands

### Single experiment

```bash
python main.py my_torcs_run --game torcs
```

Results are saved to `experiments/torcs/my_torcs_run/results/`.

### Grid search

A ready-made grid search template is included:

```bash
python grid_search.py games/torcs/config/grid_search_template.yaml --game torcs
```

You can also copy and modify one of the pre-built grid configs in `games/torcs/config/` (e.g. `gs_cmaes.yaml`, `gs_genetic.yaml`, `gs_hill_climbing.yaml`).

---

## Supported policies

Every policy below can be constructed for TORCS. Set `policy_type` in `games/torcs/config/training_params.yaml`.

| `policy_type` | Algorithm | Notes |
|---|---|---|
| `hill_climbing` | Mutate-and-keep linear policy (WeightedLinearPolicy) | Good starting point; includes probe + cold-start phases |
| `neural_net` | MLP mutate-and-keep | Non-linear behaviour; configure `hidden_sizes` |
| `epsilon_greedy` | Tabular Q-learning, ε-greedy | Classical RL baseline |
| `ucb_q` | UCB1 Q-learning (formerly `mcts`) | More systematic exploration than ε-greedy |
| `genetic` | Population of WeightedLinearPolicy, evolutionary crossover+mutation | Good for escaping local optima |
| `cmaes` | (μ/μ_w, λ)-CMA-ES over flat weight vector | Best general-purpose choice for linear policies |
| `neural_dqn` | Deep Q-network, experience replay, target network | Gradient-based neural training |
| `reinforce` | Monte Carlo policy gradient | Stochastic policy, simpler than DQN |
| `lstm` | LSTM + isotropic Gaussian ES | Useful when temporal memory matters |

Policy-specific hyperparameters go under `policy_params:` in `training_params.yaml`. See the root `README.md` or `games/tmnf/README.md` for full param reference.
