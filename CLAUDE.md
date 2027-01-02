# CLAUDE.md

## Knowledge graph

A knowledge graph of this codebase lives at `graphify-out/graph.json` (7,025 nodes,
16,446 edges, 371 communities). It is refreshed by a weekly (or manually dispatched) workflow that opens a PR with the
regenerated graph, so it can lag `main` by up to a week.

**Use `/graphify query "<question>"` instead of reading individual files when exploring
architecture, tracing a dependency, or understanding how a concept is used across the
codebase.** The graph traversal is faster and gives cross-file context that file-by-file
reading misses.

Key god nodes (highest betweenness centrality — touch everything):

| Node | File | Role |
|---|---|---|
| `ObsSpec` | `framework/obs_spec.py` | Input contract — single source of truth for observation feature names, scales, and normalization across all games |
| `ExperimentData` | `framework/analytics.py` | Output contract — every run's result flows through this dataclass |
| `BasePolicy` | `framework/policies.py` | Policy protocol — all algorithms implement this interface |
| `GreedySimResult` | `framework/analytics.py` | Per-episode result — bridges training loop and analytics |
| `SC2Client` | `games/sc2/client.py` | SC2-specific god node — high betweenness within the SC2 package; currently confined to `games/sc2/` (no imports from `framework/` or other `games/` packages) |

When a task involves any of these nodes, query the graph first to understand the blast
radius before touching code.

To regenerate the Obsidian vault locally: `/graphify --obsidian`

---

## Memory management

Grid searches run many experiments back-to-back in the same process, so unbounded
in-memory accumulation is a hard constraint, not a style preference.  Before adding
any data structure that grows over time, check that it has a clear upper bound or an
explicit eviction/trim path.

Rules that apply to every code addition:

- **Replay buffers and ring buffers** must be bounded by a configured `maxlen` /
  `capacity` and must evict old entries when full.  Never append to an unbounded list
  across episodes or simulations.
- **Per-episode or per-step bookkeeping** (reward components, action histories,
  belief grids, logging buffers) must be cleared at episode reset.  Storing these on
  `self` is fine; letting them grow across episodes is not.
- **Caches and dicts keyed on episode or step indices** must be pruned or recreated
  at episode / experiment boundaries so memory does not grow with run length.
- **Population arrays** (genetic, CMA-ES, LSTM-ES) are naturally bounded by
  `population_size`; don't accumulate the full history of all generations.
- **History lists used for analytics** (reward curves, champion logs) belong in
  `ExperimentData`, not in policy or env objects that persist across experiments.
  A training loop hands every `GreedySimResult` to `framework.sim_retention.SimRetention`,
  which strips the bulk fields (`slim()`) from all but a bounded sample.
- **Logging and debug buffers** must be off by default or bounded (e.g. a circular
  buffer of the last N entries).  Never log every step unconditionally.

When reviewing a diff, flag any `list.append`, `dict[key] =`, or `deque` that lacks
a matching size cap or reset call — those are the usual sources of slow memory leaks
across a long grid search.

---

Multi-game RL agent framework. A game-agnostic training loop and policy
set (`framework/`) drive per-game integrations (`games/<game>/`) through a
common adapter interface (`framework/game_adapter.py`), training autonomous
agents via hill-climbing / evolutionary / CMA-ES / Q-learning /
policy-gradient methods. The project began as a Trackmania Nations Forever
(TMNF) agent and now spans the games listed below.

**Runtime per game** (select with `--game`; default `tmnf`):
- TMNF: Windows (`pywin32`, `mss` window grab, `tminterface` bind to live game process), or headless Linux under Wine via `scripts/tmnf_headless/`.
- TORCS: Linux/Windows via `gym_torcs`.
- SC2: Linux/Windows/Mac via PySC2; runs headless on Linux against the Blizzard SC2 binary (`scripts/sc2_headless/install.sh --accept-eula` installs it with its Python environment).
- CarRacing: cross-platform; Gymnasium `CarRacing-v3`, pure-Python (needs `gymnasium[box2d]`, no separate game binary).
- BeamNG: BeamNG.drive (commercial) via the `beamng_gym` TCP API.
- Assetto Corsa: Assetto Corsa (commercial) via the `assetto-corsa-rl` shared-memory wrapper; launched through its own entry point (`--game assetto`).
- Rocket League: Rocket League (commercial, Windows) via the `rlgym` API + Bakkesmod (`--game rocket_league`).
- iRacing: iRacing (commercial, Windows) telemetry via `pyirsdk`, with optional vJoy live action injection (`--game iracing`).
- Atari: cross-platform, headless; Atari 2600 via `ale-py` (MIT-licensed ROMs bundled). 128-byte RAM observation, `Discrete(N)` action space. `poetry install --with atari` (`--game atari`).
- Gymnasium classic control (`gym_classic`): cross-platform, headless, pure-Python; CartPole / MountainCar / Acrobot / Pendulum (core `gymnasium` only) and LunarLander (needs `gymnasium[box2d]`), selected via `map_name`. Fast no-binary smoke test: `python main.py smoke --game gym_classic --no-interrupt` (`--game gym_classic`).
- Gymnasium MuJoCo (`gym_mujoco`): cross-platform, headless; Hopper / HalfCheetah / Walker2d / Ant / Humanoid (`-v5`), selected via `map_name` (needs `gymnasium[mujoco]`; the `mujoco` wheel is on PyPI, no licence). 3-17 continuous action dims, so only the SB3 continuous-control policies (`sac`, `td3`, `ppo`, `a2c`, `recurrent_ppo`; `poetry install --with gym_mujoco,deep_rl`) can drive it — the steer/accel/brake framework policies are gated off (see the game README). Smoke test: `python main.py smoke --game gym_mujoco --no-interrupt` (`--game gym_mujoco`).
- ViZDoom: cross-platform, headless; Doom-based pixel observations (stacked downsampled grayscale frames) via `vizdoom` (MIT, `pip install vizdoom`), `Discrete(N)` button-combination actions, only the `cnn_discrete` policy (`--game vizdoom`).
- MineRL: cross-platform; Minecraft via `minerl` (requires Java 8 + `pip install minerl`). Phase 1 uses 3-dim vector obs (compass + inventory); no pixel obs yet (`--game minerl`).

Each game ships a `games/<game>/README.md` documenting its install,
config, observation/action space, reward, and supported policies. This file
is the architecture overview — defer to those per-game READMEs for
game-specific specifics.

**Per-game reward documentation convention.** Every game README must contain
a `## Rewards` section (plural) with a Markdown table — columns
`Parameter | Default | Description` — covering every key in the game's
`reward_config.yaml`. This is where formulas, interaction effects, tuning
notes, and preset recommendations live. The YAML file itself should be a
clean list of `key: value` pairs with a single one-line header comment
pointing to the README (`# Reward configuration for <GAME>. See
games/<name>/README.md for full documentation.`). Avoid paragraph-style
explanations or multi-line comment blocks inside the YAML. Short inline
hints (e.g. `# "none" | "icm" | "rnd"` for an enum value) are acceptable
when the valid options are not obvious from context. The
`games/_template/` files show the expected pattern for new games.

The framework-side protocols a contributor implements to ship a game or a
policy are documented one file per protocol under
[`docs/framework/`](docs/framework/README.md): `GameAdapter`, the
`GameSpec` / `RunConfig` / `ProbeSpec` / `WarmupSpec` / `PolicyExtras`
config bundles, `BaseGameEnv`, `RewardCalculatorBase`, `BasePolicy`,
`ObsSpec`, and `BCAdapter`. The sections below describe how these are
configured and combined; the `docs/framework/` pages give the
per-protocol method contracts and worked examples.

---

## Repository Structure

```
gamer-ai/
├── main.py                 # Entry point — python main.py <experiment_name> [--game <game>]
├── grid_search.py          # Grid search over param combos (supports --distribute / --local-workers)
├── cross_grid_report.py    # Recursive cross-grid-search comparison report
├── redo_analytics.py       # Regenerate analytics from saved experiment data (no re-training)
├── param_explorer.py       # Interactive weight/param exploration tool
├── batch_run.sh            # Run multiple experiments back-to-back
├── setup_and_run.ps1       # Windows bootstrap script
├── scripts/                # Dev scripts (release.py, long_run.py, run_supervised.py, launch_assetto.*, show_replay_maps.py, sc2_headless/, tmnf_headless/)
├── CHANGELOG.md            # Running log of user/developer-visible changes
├── changelog.d/            # One entry file per unreleased change (assembled by scripts/release.py)
├── CONTRIBUTING.md         # Contribution guide
├── pyproject.toml
├── framework/              # Game-agnostic training loop, obs spec, analytics, base policies,
│                           #   game_adapter registry, experiment (folder lookup, promoted keys),
│                           #   parallel_eval, version, gym_support (shared Gymnasium-family helpers)
├── games/                  # Per-game integrations; each holds its own config/ master files
│   ├── tmnf/               # TMNF-specific env, reward, lidar, steering, policies, clients/, tracks/, replays/, runs/, tools/
│   ├── torcs/              # TORCS racing simulator integration
│   ├── sc2/                # StarCraft 2 integration via PySC2 (Linux-friendly, headless)
│   ├── car_racing/         # Gymnasium CarRacing-v3 (pure-Python, no game binary)
│   ├── beamng/             # BeamNG.drive via beamng_gym TCP API
│   ├── assetto_corsa/      # Assetto Corsa via assetto-corsa-rl shared memory
│   ├── rocket_league/      # Rocket League via rlgym + Bakkesmod
│   ├── iracing/            # iRacing telemetry via pyirsdk (+ optional vJoy injection)
│   ├── atari/              # Atari 2600 via ale-py (RAM observation, Discrete actions)
│   ├── gym_classic/        # Gymnasium classic control + LunarLander (pure-Python, no game binary)
│   ├── gym_mujoco/         # Gymnasium MuJoCo locomotion (Hopper/HalfCheetah/Walker2d/Ant/Humanoid; SB3 policies only)
│   ├── vizdoom/            # ViZDoom via vizdoom (pixel observation + CNN policy, Discrete actions)
│   └── minerl/             # Minecraft via MineRL (Phase 1: vector obs, pip install minerl)
├── distributed/            # Coordinator, worker, protocol for distributed grid search
├── infrastructure/         # Terraform: auth, remote_state, environment (Azure VMs)
├── docs/                   # framework/ (protocol contracts), policies/, grid_search.md, distributed.md, analytics.md, releases.md, research/
├── experiments/            # Per-experiment results (git-ignored, created at runtime)
├── tests/                  # Unit tests (see tests/README.md)
└── plans/                  # Planning notes
```

Master configs and grid-search templates live **per game** under
`games/<game>/config/` (resolved at runtime via the adapter's
`config_dir`); there is no top-level `config/` directory.

---

## Running

```bash
# Single experiment (TMNF — default)
python main.py <experiment_name> [--no-interrupt] [--re-initialize]

# Run on a different game (--game: tmnf | torcs | sc2 | car_racing | beamng | assetto | rocket_league | iracing | atari | gym_classic | gym_mujoco | vizdoom | minerl)
python main.py <experiment_name> --game torcs
python main.py <experiment_name> --game sc2
python main.py <experiment_name> --game car_racing

# Grid search over param combinations (config lives under games/<game>/config/)
python grid_search.py games/sc2/config/grid_search_template.yaml [--no-interrupt]

# Tests
python -m pytest tests/
```

Every entry point that takes an experiment takes a name or a directory
(`framework/experiment.py::find_experiment`). A name is looked up under every
`policy_type` and track of the game: one match is used (and logged), several or
a grid-search base folder are refused and listed, none starts a new run under the
master config's `policy_type`. Saved experiments hold top-level policy settings
(`POLICY_PARAM_MAP`) under `policy_params` too and are marked
`settings_format: 2` (`policy_params` is all the policy gets). For older folders
`load_training_params` takes only positive evidence (master-config comments mean a
`main.py` copy; a recorded run), and refuses when the two readings would differ;
never infer from a file's formatting. Entry points take the result from
`find_experiment(...).params`. Never write to a found folder before every check
that can refuse the run has passed: a decorated `reward_config.yaml` is staged and
written by `train_rl` through `GameSpec.before_first_write`.

First run with new name: `experiments/<track>/<name>/` created, both
master configs copied in from `games/<game>/config/`. Edit experiment
copies to tune without affecting others. `--re-initialize` starts over
(probe + cold-start again for `hill_climbing`): `train_rl` first moves the saved
policy into `<experiment>/discarded/<timestamp>/` (`framework/discard.py`,
newest 5 kept), only once the run is about to write (`start_over()`; put new
refusals before it). `--bc` uses the same move before writing BC weights, with or
without the flag. A grid search's BC warm start goes through `GameSpec.warm_start`
(the policy is built from a staged copy; `train_rl` moves and installs in
`start_over()`), and only for a folder with no progress of its own unless
`re_initialize`. A symlinked policy file or
`resume/` is refused (`check_movable`). Never delete it elsewhere, and add any new saved-state file
to `saved_policy_paths`. An SB3 crash checkpoint is resumed even with the flag,
unless its encoding is refused. `--restore-discarded <set>` swaps one back.

Other useful flags: `--track <name>` overrides the config's track/map
(e.g. `aalborg`, `CollectMineralShards`); `--workers N` overrides
`n_workers` for SC2 intra-run parallel evaluation; `--log-level` sets
verbosity (`DEBUG` / `INFO` / `WARNING` / `ERROR`, default `INFO`).
`--play` is SC2-only (see the StarCraft 2 section). `--eval` evaluates a saved policy without
training: SC2 and Atari have their own modes; `car_racing`, `gym_classic` and `gym_mujoco` play
fixed held-out seeds (`framework/evaluate.py`, reserved from training) and write a JSON summary.
Games can add scalar per-episode results to `GreedySimResult.game_extras` through
`info["episode_metrics"]` (CarRacing: the standard, unshaped score).

**Behaviour cloning (`--bc`).** Any game whose `GameAdapter` exposes a
`BCAdapter` can pre-train a policy from demonstration data before the RL
loop:

```bash
# SC2 — clone from replay files, then fine-tune
python main.py myrun --game sc2 --bc --replay-dir /path/to/replays --bc-race terran
python main.py myrun --game sc2

# TMNF — drive SimplePolicy live for 3 laps, then fine-tune
python main.py myrun --game tmnf --bc
python main.py myrun --game tmnf
```

`--bc` writes `policy_weights.yaml` (+ optional `trainer_state.npz`) and
`bc_summary.json` into the experiment directory, moving a policy already saved
there into `discarded/` first; the normal training run
picks the new weights up automatically.  Mutually exclusive with `--play` and `--eval`.
See [`docs/framework/bc_adapter.md`](docs/framework/bc_adapter.md) for the
per-game extension contract, and the per-game READMEs for game-specific
workflow details.

---

## Test suite README

`tests/README.md` documents every test (one line each, grouped by file and
area) plus a per-area "what is and isn't tested" summary and a runtime
explanation. **Whenever tests are added, removed or substantially changed,
update `tests/README.md` in the same change.** At minimum: add/remove the
file's section, and revise the relevant area's tested/not-tested paragraph if the boundary between
unit-tested logic and mocked integration shifts.

---

## Pre-commit checks

The repository uses [pre-commit](https://pre-commit.com/) to enforce YAML
validity, merge-conflict markers, end-of-file newlines, trailing whitespace,
and Ruff lint + format. **All pre-commit checks must pass before committing.**

```bash
# Install once
pip install pre-commit
pre-commit install   # installs the git hook so it runs automatically

# Run manually on all files
pre-commit run --all-files
```

Ruff's `--fix` flag auto-corrects most lint issues in-place; run
`pre-commit run --all-files` a second time after it modifies files to confirm
everything is clean before staging. **Never use `--no-verify` to skip the
hook.** Fix the underlying issue instead.

---

## Testing policy

**Do not run the test suite (`pytest`, `poetry run pytest`, etc.) while
writing or reviewing code.** CI runs the full suite automatically on PR
creation (and on every push to an open PR, and to `main`) — running it locally too is
duplicated work, not extra safety. Pre-commit's lint/format checks above are
unaffected by this and should still run as normal. If a specific test's
behavior needs to be inspected while debugging a CI failure, that's fine —
but don't run the suite (or a broad slice of it) as a routine step of making
a change.

---

## Changelog

`CHANGELOG.md` is the project's running log of user- and
developer-visible changes (new features, new config keys, breaking
changes, bug fixes, dependency changes, doc-only changes to public
files). **Every PR that introduces such a change must add an entry
file `changelog.d/<issue-or-pr>-<slug>.md`** instead of editing
`CHANGELOG.md` (format: [`changelog.d/README.md`](changelog.d/README.md));
`scripts/release.py` moves the entries into `CHANGELOG.md` at release.
Direct edits under `## [Unreleased]` are still accepted during the
transition. Trivial commits — experiment dumps,
formatting, internal refactors with no behaviour change — can be
skipped. The PR template's Documentation checklist enforces this.

---

## Pull requests

Every PR description **must** be filled in using the repo's PR template
(`.github/PULL_REQUEST_TEMPLATE.md`) — keep the section(s) that apply to
the change and delete the rest.

- **Link the issue at the top.** Put `Closes #<issue>` near the top of
  the description (above the `## Summary` section) so the PR
  auto-closes its issue on merge. Use `Refs #<issue>` for related
  issues the PR should *not* close.
- Fill in `## Summary` with 1–3 bullets on what changed and why, plus
  the bug-fix / feature / refactor detail section that matches the
  change.
- Record validation commands and complete the template's checklist —
  including the changelog entry, `README.md`, `CLAUDE.md`, and
  `tests/README.md` items where they apply.
- **Resolving review comments.** When a review comment (Copilot or human) is
  addressed, reply on that comment's thread stating what changed (e.g. the
  commit SHA) before marking it resolved. Never mark a thread resolved
  silently — an outdated diff position with no comment leaves the reviewer
  unable to tell whether it was fixed, dismissed, or simply outrun by a
  later push. If a comment is *not* being acted on, it must **never** be
  marked resolved — explain why in a top-level PR comment instead and leave
  the thread unresolved, so a human decides whether to resolve or push
  back.

---

## Issue labels

The canonical label set is documented in `CONTRIBUTING.md`. One hard
rule on top of it:

- **Documentation issues must never carry the `good first issue` label.**
  A `documentation` issue is not a `good first issue` — onboarding
  newcomers via docs work means trusting them to set the project's
  authoritative description of itself, which demands more context than a
  first contribution should. Keep the two labels mutually exclusive: if
  an issue is labelled `documentation`, do not add `good first issue`,
  and when triaging an existing issue that has both, drop
  `good first issue`.

---

## Versioning & releases

`gamer-ai` does not (yet) ship to PyPI, but it has a version number so runs can be
traced back to a known code state. The version is the latest `vX.Y.Z` git tag, read at
runtime by `framework/version.py` (`pyproject.toml` holds a placeholder). Every merge to
`main` gets a new tag from `auto-version-bump.yml`; no workflow commits to `main`.
`framework.version.code_version()` appends `+g<sha7>` (and `.dirty`), is logged at
startup, and is persisted in every run's `experiment_data.json`. Print it with
`python main.py --version`. Prepare a changelog release PR with
`python scripts/release.py 0.2.0`. Full details (runtime resolution, checking out a run's
code, release steps, SemVer rules): [`docs/releases.md`](docs/releases.md).

---

## Policies

Framework policies live in `framework/policies.py` (plus `framework/sb3_policies.py`,
`framework/alphazero.py`, `framework/cnn_policy.py`) with game-specific ones under
`games/<name>/`; all inherit `BasePolicy`, and the active one is `policy_type` in
`training_params.yaml`. `cmaes`, `neural_dqn`, `reinforce` and `lstm` are registered at the end of their
algorithm modules (`framework/{cmaes,dqn,reinforce,lstm}.py`). Everything in `framework/` is registered for every
game; a game that cannot drive one rejects it with `register_continuous_action_incompatible()`.
`tests/test_readme_policies.py` constructs every policy listed in each game README. A game with a
`Discrete(N)` action set gives `hill_climbing` / `genetic` / `cmaes` / `neural_net` / `lstm` one output
per action by wrapping `GameSpec.discrete_actions` in `framework.action_head.ScoredActions` (Atari does). Reference material, moved out of this file:

- [`docs/policies/README.md`](docs/policies/README.md) — `policy_type` tables (including the
  SB3-backed gradient policies and crash-safe resume), "Choosing a policy", "Sizing a run".
- [`docs/policies/hyperparameters.md`](docs/policies/hyperparameters.md) — per-policy
  `policy_params` tables and tuning notes (checked against the code by `tests/test_policy_docs.py`).
- [`docs/framework/policies.md`](docs/framework/policies.md) — the `BasePolicy` method contract.

When adding a policy: register its `policy_type`, add its section to
`docs/policies/hyperparameters.md` and its row to the table in `docs/policies/README.md`.

---

## Training Phases

Only `hill_climbing` runs probe and cold-start. All others go straight to greedy.

**1. Probe** (no weights file, or `--re-initialize`)
Runs 6 fixed-action episodes (brake/accel × left/straight/right, `probe_s` seconds each). Establishes reward floor for cold-start comparison; when the env has an adjustable episode limit and `probe_s` differs from the full length, the best probe action is re-run once at full length so the floor is measured at the same length as cold-start.

**2. Cold-start search**
Up to `cold_restarts` rounds of random-init hill-climbing, `cold_sims` simulations each. Stops early if any restart beats probe floor. Best policy saved, used as greedy starting point.

**3. Greedy optimisation**
`n_sims` iterations (or generations for `genetic`). Best weights saved after each improvement.

With `training_params.common_episode_seeds: true` (genetic / CMA-ES loops; SC2 minigames only) every candidate and
the champion play the same episodes, new each generation, through the env's `set_episode_seed()`, and the champion
is re-scored each generation; `adaptive_mutation` is then off. See [`games/sc2/README.md`](games/sc2/README.md).

`training_params.champion_confirm_episodes` (genetic / CMA-ES loops, default 0 = off) makes a challenger win that many
further episodes before it replaces the champion. See [`docs/policies/README.md`](docs/policies/README.md).

---

## Status board and long-run reports

The `status-board` skill gives a status page its general structure; what a run's report shows is defined here. These
tools exist: the seeded StarCraft II scorer (`python -m games.sc2.benchmark score <dir> --seeds 100 --out <file>`), the
paired difference, standard error and higher / same / lower count (`python -m framework.compare_eval <a> <b>`), the
StarCraft II episode recorder and replay viewer (`python -m games.sc2.tools.record_episodes`, with `--check` against the
scored file, and `python -m games.sc2.tools.build_viewer`;
[usage](games/sc2/README.md#recording-episodes-and-the-replay-viewer)), and recording a TMNF lap with a saved model
(`main.py <experiment> --game tmnf --eval`). No tool in the repository yet does the
following, so write it for the report: the best LAP's ANIMATED race trace with controls (`best_lap_trace.json.gz` is its source; `best_lap_trace.png` is static).

**Every long run's report**
- What ran and why, parameters that differ from the master config, start and finish (UTC).
- One headline figure in the game's own score, never the shaped training reward; from the evaluation command where one
  exists (`--eval`). StarCraft II minigames use the seeded evaluation below (`games.sc2.benchmark score --seeds`; without
  `--seeds` it gives an unseeded, unpaired score).
- Against a baseline (untrained, random play or an earlier run) and a level that counts as good (solved threshold or
  reference score). Label which is which; never present a baseline as a target.
- One small chart per question, a curve over training, caveats (what was not verified, what flatters the number).
- Policies are compared on the same episodes: paired difference, standard error, count scored higher, same and lower.

**Trackmania (TMNF)**
- Best lap time is mandatory, against the track's bronze, silver, gold and author times
  ([table](games/tmnf/README.md#medal-times)). Also laps finished, and median lap time over training.
- Lap times are the game's own finish times, and only a lap the game reports is finished. Times from runs before #599
  were taken at 98% centre-line progress, late or early by track, and a medal comparison with them must say so.
- Throttle and brake application, and an ANIMATED race trace of the best lap: XY (world x/z) from above against the
  centre line (`games/tmnf/tracks/aNN.npy` for track `aNN_centerline`), a car moving along it coloured by speed, with
  steering, throttle and brake as they were at each point, sideways distance along the lap and the first finished lap.
- Controls of the best lap: `<experiment>/best_lap_trace.json.gz` (every tick; kept by all training runs since #723).
  Otherwise a recording (`record_episodes: true`, off by default, or `main.py <experiment> --game tmnf --eval` on the
  saved model) or the training traces (`throttle_state`, `time_ms`; SB3 runs saved before #723 have none).
  Without recorded controls show only values derived from the motion (speeding up or slowing, turning), labelled as
  derived.
- After a finish the car respawns and the episode runs on (unless it crashes or stalls) to its time limit, one race per
  lap: cut each trace at the race's `finish_time_ms`.

**CarRacing**
- From `--eval` (100 held-out tracks, default 20 s episode): mean score against 900 (solved), share of laps completed,
  median lap time against the run's target. Compare runs on these three and over training. `--eval` takes the SB3
  policies, `hill_climbing`, `genetic`, `neural_net` and `cmaes` only.

**StarCraft II minigames**
- Mean game score over 100 episodes on a fixed seed set (`benchmark score --seeds 100`, default start 100000), against the start policy or random play, and a reference for the map (a hand-written script, or a figure from
  `games/sc2/config/benchmark_references.yaml`, named as such).
- A replay viewer of four episodes (best, worst, median, typical), trained policy and baseline from the same seed: unit
  positions, the order at each step, one scrubber. Both playfields, their captions and order strips and the Play control
  fit on one phone screen; keep the episode picker, captions and legend compact or folded. Show a recording only if it
  reproduces the scored episode exactly.

**Other games**
- Its standard score, plus any threshold or reference in its README. Add a subsection at its first long run.

**Operating rules for long runs**
- At most three training runs at a time, across all games.
- Runs sharing a machine get `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.
- Start them through `scripts/long_run.py` ([runbook](docs/long_runs.md)); status pages read its `runs/<run-name>`.

---

## Configuration and per-game reference

Each game keeps its own master configs under `games/<game>/config/`; keys are documented in the
game's README (`## Rewards` table for `reward_config.yaml`). Reference material moved out of this file:

- TMNF config tables, observation/action space, termination, warmup, LIDAR, threading:
  "Framework reference" at the end of [`games/tmnf/README.md`](games/tmnf/README.md).
- StarCraft 2 (setup, config knobs, supported policies, reward tuning, action/observation space,
  intra-run parallel evaluation): "Framework reference" at the end of
  [`games/sc2/README.md`](games/sc2/README.md).
- Grid search: [`docs/grid_search.md`](docs/grid_search.md).
- Long runs in ephemeral containers (`scripts/long_run.py`, snapshot branches `runs/<name>`;
  `framework/run_budget.py` makes `n_sims` / `total_timesteps` an absolute target across chunks):
  [`docs/long_runs.md`](docs/long_runs.md).
- Distributed training and Azure infrastructure: [`docs/distributed.md`](docs/distributed.md)
  (operational commands in `infrastructure/README.md`).
- Analytics and `GameAnalytics` capability flags: [`docs/analytics.md`](docs/analytics.md).
- Framework protocols (`GameAdapter`, `BaseGameEnv`, `ObsSpec`, ...): [`docs/framework/README.md`](docs/framework/README.md).

---

## Dependencies

Managed by Poetry. Run `poetry install` from repo root.

Core deps (always installed): `numpy`, `gymnasium`, `pyyaml`, `matplotlib`.
Game- and tooling-specific deps live in Poetry groups:

| Group | Installs | For |
|---|---|---|
| `tmnf` *(optional)* | `pandas`, `scipy`, `tensorboard`, `opencv-python`, `pygbx`, plus `mss`, `pywin32`, `tminterface` (Windows-only, `sys_platform == 'win32'` markers) | TMNF (Windows) + LIDAR — `poetry install --with tmnf`. SB3 policies on TMNF also need `--with deep_rl`. |
| `tmnf-test` | `pytest`, `scipy` | Running the unit suite |
| `docs` *(optional)* | `graphifyy` | Knowledge-graph tooling (`graphify-out/`); CI installs it with pip, not needed to run or test. |
| `torcs` | *(empty group)* | TORCS — `gym_torcs` installed from source (not on PyPI) |
| `sc2` *(optional)* | `pysc2`, `protobuf` | StarCraft 2 — `poetry install --with sc2` |
| `assetto_corsa` *(optional)* | `assetto-corsa-rl` | Assetto Corsa — `poetry install --with assetto_corsa` |
| `atari` *(optional)* | `ale-py` (MIT-licensed Atari 2600 ROMs bundled) | Atari — `poetry install --with atari` |
| `vizdoom` *(optional)* | `vizdoom` (MIT; headless on Linux) | ViZDoom — `poetry install --with vizdoom` |
| `deep_rl` *(optional)* | `stable-baselines3`, `sb3-contrib` (pulls `torch`) | Gradient deep-RL policies (`ppo`, `a2c`, `sac`, `td3`, `qr_dqn`, `recurrent_ppo`) — `poetry install --with deep_rl`. Cross-platform. |
| `gym_classic` *(optional)* | `gymnasium[classic-control]` (`pygame`) | Gymnasium classic control — training needs only core `gymnasium`; this group just adds pygame for `render_mode`. LunarLander also needs the box2d extra: `poetry install --with gym_classic,car_racing`. |
| `gym_mujoco` *(optional)* | `gymnasium[mujoco]` (`mujoco`, `imageio`) | Gymnasium MuJoCo locomotion. Add `deep_rl` for the SB3 policies, the only ones that can drive these multi-joint continuous action spaces: `poetry install --with gym_mujoco,deep_rl`. |
| `car_racing` *(optional)* | `gymnasium[box2d]` (`box2d`, `swig`, `pygame`) | CarRacing — `poetry install --with car_racing`. Cross-platform; add `deep_rl` too for SAC/PPO/etc. (`--with car_racing,deep_rl`). |

BeamNG needs `beamng-gym` (`pip install beamng-gym`), pulled in outside the
Poetry groups — see `games/beamng/README.md`.

`tminterface`, `pygbx`, and `gym_torcs` are not on PyPI — install from
source before `poetry install`. Optional groups (`sc2`, `assetto_corsa`,
`atari`) are skipped by default so a Windows-only TMNF setup doesn't pull
in their stacks.
