# Policy hyperparameters

Moved from `CLAUDE.md` (#539). One `###` section per policy, each with a `Param | Default | Description` table.
`tests/test_policy_docs.py` asserts these tables match the registered `VALID_POLICY_PARAMS` and defaults.
Selection and sizing guidance: [`README.md`](README.md).

### WeightedLinearPolicy

Three independent linear heads (steer, accel, brake), each
`dot(weights, normalised_obs)`. Weights stored in YAML. `mutated(scale, share)`
adds Gaussian noise to random `share` fraction of weights; features are
pre-normalised so all contribute equally per mutation step. Auto-migrates
existing weight files when new observation features are added.

**Hyperparams** (in `policy_params`): none.

Two optional output switches, both off by default and shared with `genetic` and
`cmaes`: `bias_term: true` adds one constant weight (`bias`) to each head, and
`proportional_pedals: true` clips accel and brake to [0, 1] instead of
thresholding them. A weights file records the ones that are on and refuses to
load with other settings. CarRacing's configs turn both on. They are not
applied by TMNF's probe / cold-start phase, which rejects them.

**Reasonable choices / tune first**: the useful knobs live in
`training_params.yaml`, not `policy_params`. Start with `mutation_scale` around
`0.02–0.1`, `mutation_share` around `0.3–1.0`, and `n_sims` around `50–200`.
If this cannot beat a hand-coded baseline, fix the reward or observation design
before moving to a larger policy.

### NeuralNetPolicy

Small MLP policy trained via the same mutate-and-keep loop as
`WeightedLinearPolicy`.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `hidden_sizes` | `[16, 16]` | Hidden layer widths of the policy MLP |

**Reasonable choices / tune first**: start with `[16, 16]`, move to `[32, 32]`
or `[64, 64]` when the linear policy is clearly underfitting, and avoid going
much larger unless you also raise the episode budget. This is still a
one-episode-per-mutation policy.

### EpsilonGreedyPolicy

Tabular Q-learning with ε-greedy exploration over the game's discrete action
set. Exploration decays **per episode**.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `epsilon` | `1.0` | Initial exploration rate |
| `n_bins` | `4` | Observation bins per feature; see [How states are formed](#how-states-are-formed) |
| `max_states` | `None` | Cap on stored states (`None`: derived from the observation size, at most 500,000); least-recently-used states are evicted (and logged once) past it |
| `epsilon_decay` | `0.995` | Multiplicative ε decay applied at episode end |
| `epsilon_min` | `0.05` | Floor on ε after decay |
| `alpha` | `0.1` | Q-learning step size |
| `gamma` | `0.99` | Discount factor |

#### How states are formed

Used by `epsilon_greedy` and `ucb_q`. Each observation feature is divided by its
`ObsSpec` scale, clipped to [-1, 1] and put in one of `n_bins` equal-width bins.
The table key is the tuple of bin numbers.

- With an even `n_bins`, zero is a bin edge, so the sign of every feature is
  part of the state. With an odd one, small values of either sign share the
  middle bin (on MountainCar, `n_bins: 3` puts most steps in one state).
- `ObsSpec` records no lower bound, so a feature that is never negative (Atari
  RAM, most SC2 features) uses only the upper half of the bins: two levels at
  `n_bins: 4`, split at half the scale. At `n_bins: 2` it is constant.
- A feature that stays far below its scale lands in the same bin all run.
- The table holds at most `max_states` states. A state costs more the more
  features and actions it has, so without `max_states` the cap is derived to
  keep the table, saving included, around 1 GB, at most 500,000 states. The
  chosen cap is logged.

  | Observation | features, actions | default cap | full table: held / saving / file |
  |---|---|---|---|
  | CartPole and other small ones | 4, 2 | 500,000 | about 0.2 / 0.25 GB / 25 MB |
  | Atari RAM | 128, 18 | about 340,000 | 0.55 / 0.88 / 0.31 GB |
  | SC2 `rich` | 323, 66 | about 146,000 | 0.53 / 0.91 / 0.36 GB |
  | SC2 `rich` with belief | 3,395, 66 | about 18,000 | 0.51 / 0.90 / 0.37 GB |

  The last three rows are the process's memory growth measured with a full
  table; loading one takes less than saving it.

  An explicit `max_states` is kept, but refused when the estimated peak while
  saving (about `16 x features + 16 x actions + 600` bytes per state) exceeds the
  memory the process may use (RAM or the cgroup limit). That estimate is per
  process: `--local-workers N` needs it N times.
- The saved table records how its states were formed and with which `n_bins`.
  A table saved by an older version, with another `n_bins`, or with other
  observation features or scales (as recorded in
  `policy_weights_obs_scales.json`; without that record they cannot be compared
  and the table loads) is refused: train under a new experiment name, or pass
  `--re-initialize`. A table holding more states than the derived cap is refused
  too, naming the `max_states` to set.

**Reasonable choices / tune first**: tune `n_bins` first because it controls
whether the table is even usable; `4–6` is the practical range before the state
space explodes. Then tune exploration: `epsilon: 0.8–1.0`,
`epsilon_decay: 0.99–0.999`, `epsilon_min: 0.02–0.1`. Keep `alpha` in
`0.05–0.2` and `gamma` in `0.95–0.995`.

### UCBQPolicy

Tabular online Q-learning with UCB1 action selection instead of ε-greedy.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `c` | `1.41` | UCB1 exploration constant |
| `alpha` | `0.1` | Q-learning step size |
| `gamma` | `0.99` | Discount factor |
| `n_bins` | `4` | Observation bins per feature; see [How states are formed](#how-states-are-formed) |
| `max_states` | `None` | Cap on stored states (`None`: derived from the observation size, at most 500,000); least-recently-used states are evicted (and logged once) past it |

States are formed as for [`epsilon_greedy`](#how-states-are-formed).

**Reasonable choices / tune first**: again, make sure `n_bins` (`4–6`) keeps
the table size manageable. Then tune `c`: `0.5–2.0` is the useful range, with
smaller values exploiting earlier and larger values forcing more coverage.
`alpha` and `gamma` usually stay in the same `0.05–0.2` / `0.95–0.995` ranges
as `epsilon_greedy`.

### GeneticPolicy

Maintains a population of `WeightedLinearPolicy` instances. Each generation:
evaluate all individuals (`eval_episodes` episodes each, averaged), keep top
`elite_k` unchanged, breed the rest via uniform crossover between two random
elites + mutation. Best individual ever seen = champion, saved to YAML for
inference.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `population_size` | `10` | Individuals evaluated per generation |
| `elite_k` | `3` | Top individuals copied unchanged into the next generation |
| `mutation_scale` | `0.1` | Std-dev of Gaussian mutation noise |
| `mutation_share` | `1.0` | Fraction of weights perturbed per child |
| `eval_episodes` | `1` | Episodes per individual per generation (averaged for fitness) |
| `bias_term` | `False` | Add a constant `bias` weight to each head |
| `proportional_pedals` | `False` | Accel / brake clipped to [0, 1] instead of on/off |

**Reasonable choices / tune first**: tune `population_size` and
`mutation_scale` first. `population_size: 10–40` is typical; raise it when the
reward is noisy or crossover quality matters more than wall clock. Keep
`elite_k` small — about `10–20%` of the population, and always less than
`population_size` — so you preserve good individuals without collapsing
diversity. `mutation_scale: 0.02–0.15`, `mutation_share: 0.25–1.0`, and
`eval_episodes: 1–3` cover most use cases.

### CMAESPolicy

Implements `(μ/μ_w, λ)-CMA-ES` (Hansen 2016) over the concatenated
`[steer | accel | brake]` weight vector of `WeightedLinearPolicy`
(~63 dimensions for the base observation space).

**Training loop** (called from `_greedy_loop_cmaes`):
1. `sample_population()` — draw λ offspring from `N(mean, σ²·C)` using cached eigen-factorization `C = B D² Bᵀ`
2. Evaluate each offspring for `eval_episodes` episodes → average reward → reward vector
3. `update_distribution(rewards)` — weighted mean recombination (top μ = λ//2 elites), cumulative step-size adaptation (CSA) for σ, and rank-1 + rank-μ covariance updates

**Key properties**: `population_size` (λ), `sigma` (current σ), `champion_reward`.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `population_size` | `20` | λ — offspring sampled per generation |
| `initial_sigma` | `0.3` | Starting step size (adapts via CSA each generation) |
| `eval_episodes` | `1` | Episodes per individual per generation (averaged for fitness) |
| `bias_term` | `False` | Add a constant `bias` weight to each head |
| `proportional_pedals` | `False` | Accel / brake clipped to [0, 1] instead of on/off |
| `initial_accel_bias` | `0.0` | Accel bias of the initial search mean (needs `bias_term`) |
| `initial_brake_bias` | `0.0` | Brake bias of the initial search mean (needs `bias_term`) |
| `covariance` | `"full"` | `"full"`: a weights × weights covariance matrix. `"diagonal"`: one variance per weight (sep-CMA-ES, below) |

`n_sims` controls generations; total episodes = `n_sims × population_size × eval_episodes`. No `mutation_scale` tuning is needed — σ adapts automatically.

> **Budget note**: `eval_episodes > 1` multiplies total episode count by that factor. For `GeneticPolicy` the same formula applies: `n_sims × population_size × eval_episodes`. Keep `eval_episodes: 1` in grid-search templates unless you are explicitly studying variance reduction vs. episode budget.

#### Diagonal covariance (sep-CMA-ES)

`covariance: diagonal` (for `cmaes` and `sc2_cmaes`) is the separable CMA-ES of R. Ros and
N. Hansen, "A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity", PPSN X,
2008 (INRIA RR-6498). The covariance is held as its diagonal, and its learning rate is
`(n + 2) / 3` times the paper's default (capped at 1); mean and step-size control are unchanged.
Memory and time per update are linear in the weight count `n`, but it cannot learn that two
weights should move together.

The full mode needs about `9 × 8 × n²` bytes at its peak (23 MiB at 576 weights, 5 GiB at 8,732)
and refuses to start when that exceeds the installed memory or the process's cgroup limit (neither
is read on Windows). Use `diagonal` above a few thousand weights, where the full covariance barely
adapts at these population sizes anyway, and wherever the full one does not fit (above roughly ten
to twenty thousand weights). The
[SC2 README](../../games/sc2/README.md#covariance-full-or-diagonal) lists the weight counts.

The saved `trainer_state.npz` belongs to one mode: resuming it with the other is an error, so keep
`covariance` as it was. Deleting that file is the only way to switch an experiment; it discards the
trained distribution and keeps the champion as the starting mean of a fresh one. In a grid config,
`covariance` can also be a top-level `training_params` key (`covariance: [full, diagonal]` sweeps
it); the experiment's saved `training_params.yaml` holds it under `policy_params`.

`save()` writes the champion in `WeightedLinearPolicy` YAML format so analytics,
weight heatmaps, and inference work unchanged.

**Reasonable choices / tune first**: `initial_sigma` is the first knob to move.
Use `0.1–0.2` when resuming from a decent champion or when rewards are already
smooth, and `0.3–0.5` when you need broader early exploration. Keep
`population_size` around `12–40`; larger populations help on noisy tasks but
scale cost linearly. Prefer `eval_episodes: 1` unless one lucky episode often
mis-ranks offspring.

### NeuralDQNPolicy

MLP Q-network (pure numpy) with experience replay and a periodically-synced
target network. Action space is the 9-element discrete set
(`DISCRETE_ACTIONS`). ε-greedy exploration decays linearly from
`epsilon_start` to `epsilon_end` over `epsilon_decay_steps` environment steps.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `hidden_sizes` | `[64, 64]` | Hidden layer widths of the Q-network MLP |
| `replay_buffer_size` | `10000` | Max transitions stored in the replay buffer |
| `batch_size` | `64` | Transitions sampled per gradient update |
| `min_replay_size` | `500` | Buffer must reach this size before training starts |
| `target_update_freq` | `200` | Steps between copying online weights → target network |
| `learning_rate` | `0.001` | Adam-style gradient step size |
| `epsilon_start` | `1.0` | Initial exploration rate |
| `epsilon_end` | `0.05` | Final exploration rate |
| `epsilon_decay_steps` | `5000` | Steps over which ε decays linearly |
| `gamma` | `0.99` | Discount factor |
| `double_dqn` | `true` | Use a Double-DQN target (online net selects the bootstrap action, target net evaluates it). `false` = vanilla `max_a Q_target`. |
| `dueling` | `false` | Dueling architecture: split the head into a value stream + advantage stream, aggregated as `Q = V + (A − mean A)`. Opt-in (changes the weight-file shape). |
| `huber_loss` | `true` | Huber (smooth-L1) loss: clamp the TD residual to ±`huber_kappa` for a bounded gradient. `false` = MSE. |
| `huber_kappa` | `1.0` | Huber band half-width. |
| `max_grad_norm` | `10.0` | Global-norm gradient clip applied before the Adam step. `null` disables clipping. |

> `double_dqn`, `huber_loss`, and `max_grad_norm` default to the upgraded
> (SB3-aligned) behaviour; `dueling` stays opt-in. Set `double_dqn: false`,
> `huber_loss: false`, `max_grad_norm: null` to recover the old vanilla DQN.
> All apply to `neural_dqn` (TMNF) and `sc2_neural_dqn` too.

**Reasonable choices / tune first**: size this run in **env steps**, not just
episodes. A good first pass is to keep `epsilon_decay_steps` at roughly
`25–75%` of the total env-step budget, `min_replay_size` at about `1–10%` of
`replay_buffer_size`, and `target_update_freq` in the same order of magnitude
as one to a few episode lengths (`200–2000` steps for short racing episodes).
Start with `hidden_sizes` around `[64, 64]` or `[128, 128]`,
`batch_size: 32–128`, `replay_buffer_size: 10_000–100_000`,
`learning_rate: 1e-4–3e-3`, and `epsilon_end: 0.02–0.1`. Only enable
`dueling` after the vanilla upgraded defaults are stable.

### REINFORCEPolicy

Monte Carlo policy-gradient over the discrete action set. Collect full
episodes, compute discounted returns, optionally subtract a running-mean
baseline, then update the softmax policy network via gradient ascent.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `hidden_sizes` | `[64, 64]` | Hidden layer widths of the policy MLP |
| `learning_rate` | `0.001` | Gradient step size |
| `gamma` | `0.99` | Discount factor for return computation |
| `entropy_coeff` | `0.01` | Entropy regularisation weight (encourages exploration) |
| `baseline` | `"running_mean"` | Return baseline: `"running_mean"` or `"none"` |

**Reasonable choices / tune first**: tune `learning_rate` first
(`3e-4–3e-3`), then `entropy_coeff` (`0.0–0.05`) to keep exploration alive
without washing out the reward signal. `[64, 64]` is a good default hidden
stack; go to `[128, 128]` only when you have enough episodes to support it.
`baseline: "running_mean"` is the sensible default unless you are debugging the
raw Monte-Carlo estimator.

### LSTMEvolutionPolicy

LSTM recurrent policy trained by evolutionary search over flattened network
weights. The hidden state resets each episode; at each step the LSTM receives
the current observation and emits logits over the discrete action set.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `hidden_size` | `32` | LSTM hidden/cell state dimensionality |
| `population_size` | `20` | λ — offspring evaluated per generation |
| `initial_sigma` | `0.05` | Starting perturbation scale (smaller than CMAESPolicy because the LSTM weight space is larger) |

**Reasonable choices / tune first**: only pay for this policy when memory is
actually useful. `hidden_size: 16–64` covers most cases; larger hidden states
make the search space much bigger. Keep `population_size` around `10–30` and
`initial_sigma` around `0.02–0.1`; if the search explodes, lower
`initial_sigma` before shrinking the hidden state.

### AlphaZeroMCTSPolicy

AlphaZero-style policy/value MCTS over a **cloneable** simulator. Every action
selection expands a PUCT tree using cloned env states, then trains a shared
policy/value network from self-play targets.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `n_simulations` | `32` | Tree-search expansions per real env decision |
| `c_puct` | `1.5` | PUCT exploration constant |
| `gamma` | `0.99` | Discount factor used for value targets |
| `hidden_sizes` | `[64, 64]` | Hidden layer widths of the shared policy/value MLP |
| `learning_rate` | `0.001` | Gradient step size for the policy/value net |
| `temperature` | `1.0` | Visit-count temperature when sampling self-play actions |
| `dirichlet_alpha` | `0.3` | Dirichlet prior concentration for root exploration noise |
| `dirichlet_frac` | `0.25` | Fraction of root prior replaced by Dirichlet noise |
| `value_loss_coef` | `1.0` | Weight on the value-loss term during training |
| `train_batch_size` | `32` | Minibatch size for self-play updates |
| `seed` | `null` | RNG seed for reproducibility |

**Reasonable choices / tune first**: tune `n_simulations` first because it is
the dominant wall-clock multiplier; `16–128` is the practical range. Then tune
`c_puct` (`1.0–2.5`) and `temperature` (`0.3–1.0`) depending on how sharp you
want self-play exploration to be. Keep the net modest (`[64, 64]` or
`[128, 128]`) unless the cloneable simulator is cheap enough to feed it.

### PPOPolicy

Stable-Baselines3-backed PPO. The framework now hands training over to SB3's
own loop (`LOOP_TYPE = "sb3"`), so the budget is **env steps**, not one PPO
update per episode. Works on the framework's non-SC2 games with native
SB3-compatible action spaces (for example, TMNF's `Box` action space).

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `n_steps` | `SB3 default` | Rollout length per update |
| `batch_size` | `SB3 default` | Minibatch size |
| `n_epochs` | `SB3 default` | Optimisation passes per rollout |
| `gae_lambda` | `SB3 default` | GAE smoothing |
| `clip_range` | `SB3 default` | PPO clipping epsilon |
| `ent_coef` | `SB3 default` | Entropy-bonus coefficient |
| `vf_coef` | `SB3 default` | Critic-loss coefficient |

**Reasonable choices / tune first**: `ppo` is the safest first SB3 baseline.
Tune `total_timesteps` first, then `n_steps` and
`batch_size`. Useful override ranges are `n_steps: 256–2048`,
`batch_size: 64–256`, `n_epochs: 4–10`, `gae_lambda: 0.95–0.99`, and
`clip_range: 0.1–0.3`. Leave `learning_rate` on the SB3 default unless you have
a reason to try `1e-4–3e-4`.

### A2CPolicy

Stable-Baselines3 A2C. Lighter-weight than PPO, but usually a weaker default.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `n_steps` | `SB3 default` | Rollout length before each synchronous update |
| `gae_lambda` | `SB3 default` | GAE smoothing |
| `ent_coef` | `SB3 default` | Entropy-bonus coefficient |
| `vf_coef` | `SB3 default` | Critic-loss coefficient |

**Reasonable choices / tune first**: prefer `ppo` unless you want a smaller,
faster on-policy baseline. Keep `n_steps` fairly short (`5–32`) and use
`gae_lambda: 0.9–0.99`, `ent_coef: 0.0–0.01`, and `vf_coef: 0.5–1.0`. If A2C is
unstable, increasing the total step budget usually helps more than widening the
network.

### SACPolicy

Stable-Baselines3 Soft Actor-Critic for native continuous `Box` action spaces.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `warm_start_replay_buffer` | `false` | Also copy its replay buffer (rewards in it come from the old reward config) |
| `buffer_size` | `SB3 default` | Replay-buffer capacity |
| `batch_size` | `SB3 default` | Minibatch size |
| `tau` | `SB3 default` | Target-network Polyak averaging factor |
| `train_freq` | `SB3 default` | Environment steps between optimisation phases |
| `learning_starts` | `SB3 default` | Warmup steps before updates start |
| `ent_coef` | `SB3 default` | Entropy coefficient (`"auto"` in SB3 by default) |

**Reasonable choices / tune first**: `sac` is the first gradient-RL policy to
try on continuous control. Spend your budget on `total_timesteps` and
`buffer_size` before changing architecture. Good override ranges are
`buffer_size: 50_000–1_000_000`, `batch_size: 128–512`, `tau: 0.005–0.02`,
`train_freq: 1–16`, and `learning_starts: 1_000–10_000`. Leave `ent_coef` on
SB3's automatic default unless you have a strong reason not to.

### TD3Policy

Stable-Baselines3 Twin Delayed DDPG for native continuous `Box` action spaces.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `warm_start_replay_buffer` | `false` | Also copy its replay buffer (rewards in it come from the old reward config) |
| `buffer_size` | `SB3 default` | Replay-buffer capacity |
| `batch_size` | `SB3 default` | Minibatch size |
| `tau` | `SB3 default` | Target-network Polyak averaging factor |
| `train_freq` | `SB3 default` | Environment steps between optimisation phases |
| `learning_starts` | `SB3 default` | Warmup steps before updates start |
| `policy_delay` | `SB3 default` | Critic updates per actor update |

**Reasonable choices / tune first**: choose `td3` when you want a deterministic
continuous-control baseline after trying `sac`. The same `buffer_size`,
`batch_size`, `tau`, and `learning_starts` ranges apply; `policy_delay: 2–4` is
the main extra knob. If TD3 is brittle, increase total steps before increasing
network size.

### QRDQNPolicy

SB3-Contrib QR-DQN. The framework wraps the env's continuous action `Box` into a
discrete index over `discrete_actions`, then learns a distributional value
function over that discrete set.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `warm_start_replay_buffer` | `false` | Also copy its replay buffer (rewards in it come from the old reward config) |
| `buffer_size` | `SB3 default` | Replay-buffer capacity |
| `batch_size` | `SB3 default` | Minibatch size |
| `learning_starts` | `SB3 default` | Warmup steps before updates start |
| `target_update_interval` | `SB3 default` | Steps between target-network syncs |
| `train_freq` | `SB3 default` | Environment steps between optimisation phases |
| `exploration_fraction` | `SB3 default` | Fraction of total training spent decaying ε |
| `exploration_final_eps` | `SB3 default` | Final ε after decay |
| `n_quantiles` | `SB3 default` | Number of value-distribution quantiles |

**Reasonable choices / tune first**: use `qr_dqn` when you want an SB3-managed
value learner over a discrete action library. The most important knobs are
`total_timesteps`, `exploration_fraction`, and `target_update_interval`.
Reasonable override ranges are `buffer_size: 50_000–500_000`,
`batch_size: 32–256`, `learning_starts: 1_000–10_000`,
`target_update_interval: 500–5_000`, `exploration_fraction: 0.1–0.5`,
`exploration_final_eps: 0.01–0.1`, and `n_quantiles: 25–200`.

### RecurrentPPOPolicy

SB3-Contrib Recurrent PPO with an LSTM policy network. This is the
gradient-trained counterpart to the ES-trained `lstm`.

**Hyperparams** (in `policy_params`):

| Param | Default | Description |
|---|---|---|
| `total_timesteps` | `n_sims × steps_per_sim` | Total SB3 env-step budget; overrides `steps_per_sim` when set explicitly |
| `steps_per_sim` | `1000` | Fallback env-step budget per `n_sims` unit |
| `learning_rate` | `SB3 default` | Passed through to SB3 only when set |
| `gamma` | `SB3 default` | Discount factor override |
| `hidden_sizes` | `SB3 default` | Hidden layer widths override for `policy_kwargs.net_arch` |
| `seed` | `null` | RNG seed override |
| `verbose` | `0` | SB3 logging verbosity |
| `checkpoint_freq` | `10000` | Env steps between resume checkpoints (model + replay buffer for off-policy algos); `*_sb3_checkpoint.zip` — `0` disables periodic saves (a final checkpoint is still written when training ends) |
| `warm_start_from` | `unset` | Start a new experiment from another's saved model: its directory or a model `.zip` ([warm start](README.md#warm-start)) |
| `warm_start_model` | `final` | Which file of that directory: `final` (last checkpoint) or `best` (best training episode) |
| `n_steps` | `SB3 default` | Rollout length per update |
| `batch_size` | `SB3 default` | Minibatch size |
| `n_epochs` | `SB3 default` | Optimisation passes per rollout |
| `gae_lambda` | `SB3 default` | GAE smoothing |
| `clip_range` | `SB3 default` | PPO clipping epsilon |
| `ent_coef` | `SB3 default` | Entropy-bonus coefficient |

**Reasonable choices / tune first**: pick this when partial observability
matters and you still want gradient training. Start with the same PPO-style
budget logic, but keep `n_steps` a bit shorter (`128–1024`) so the recurrent
state updates more often. `batch_size: 64–256`, `n_epochs: 4–10`,
`gae_lambda: 0.95–0.99`, and `clip_range: 0.1–0.3` are sensible override
ranges.

## SC2 linear policies (`sc2_genetic`, `sc2_cmaes`)

These take the parameters of `GeneticPolicy` / `CMAESPolicy` above (with their own defaults, see the
[SC2 README](../../games/sc2/README.md#supported-policies)) plus `fn_subset`, which limits the
function-id head to a named preset (`minigame_move`) or an explicit list of ids / names; unset means
all functions. `sc2_cmaes` also takes `covariance`. Details and the matching rules for saved weights:
[Function subset](../../games/sc2/README.md#function-subset-fn_subset). They also take `initial_fn_bias`
(function name to starting weight on the constant input, unset by default); see
[Starting prior](../../games/sc2/README.md#starting-prior-initial_fn_bias).
With `obs_spec_preset: per_unit` the policy is one shared per-unit scorer instead: `fn_subset` and
`initial_fn_bias` are rejected, and `initial_weights` (a reference name or an order-to-weights mapping,
unset by default, rejected with other presets) sets the start. See
[Per-unit control](../../games/sc2/README.md#per-unit-control-issue-766).

## SC2 REINFORCE (`sc2_reinforce`)

`hidden_sizes`, `learning_rate`, `gamma` and `entropy_coeff` mean what they do for `reinforce` above
(defaults `[128, 64]`, `0.0003`, `0.995`, `0.05`), plus:

| Param | Default | Description |
|---|---|---|
| `baseline` | `"value"` | `"value"`: a linear value head on the trunk and generalised advantage estimation. `"running_mean"` or `"none"`: discounted returns normalised over the episode, as before |
| `gae_lambda` | `0.95` | Lambda of the advantage estimate, in `[0, 1]`; used only by `"value"` |
| `spatial_std` | `0.1` | Standard deviation of the click position, as a fraction of the screen (`0.1` is about 6 px at `screen_size: 64`). Must be positive |

The click is sampled from a Gaussian around the spatial head's sigmoid output and clipped to the
screen; this is the only exploration in x/y. It stays fixed for the whole run. A smaller value
clicks more precisely but explores less, and makes each update larger (the gradient scales with
`1 / spatial_std`). `--play` and `--eval` click at the mean. `entropy_coeff` applies to the
function head only. Like the other hyperparameters, the value saved in `policy_weights.yaml` wins
on resume; edit that file to change it for an existing run.

**Baseline.** With `"running_mean"` or `"none"` a step is scored by the whole discounted rest of the
episode, normalised over the episode. That score falls towards the end of every episode whatever the
agent does, and at `gamma` `0.995` the trend swamps the effect of a click: on a 60-step toy task the
click moved away from its target. `"value"` scores a step by how much better things went than the
value head expected, weighting later steps by `(gamma * gae_lambda)^k`, and learns the same task. The
value head is a ridge regression on the trunk's output, so it has no learning rate of its own. The
evidence is from toy tasks only; nothing has been checked in a game.

At a time limit the value of the last step's next observation is added on. An episode that ends
for good gets nothing added: a won or lost ladder game, or one that ends with no own units left (no
army unit and no own pixel on screen). Value predictions are clipped to the largest absolute reward
seen divided by `(1 - gamma)`, which no discounted return can exceed, so the head cannot run away.

A run resumes with the `baseline` saved in its `policy_weights.yaml`, so runs started before
`"value"` existed keep `"running_mean"`. To switch one, edit that file.

**Learning rate.** The spatial head takes large steps, so a high learning rate can wander away from
clicks cloned by `--bc`. Keep `learning_rate` at `0.003` or below: in a synthetic check with a reward
unrelated to the click, `0.01` and above drove the mean click to the screen edge on some seeds, where
it recovers very slowly. `0.003` is not a guarantee. A run already stuck at the edge does not recover
by lowering the rate; restart it with `--re-initialize`.
