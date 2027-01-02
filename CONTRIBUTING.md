# Contributing to gamer-ai

Thanks for thinking about contributing! `gamer-ai` started as a Trackmania
Nations Forever experiment and has grown into a small multi-game RL
framework — TMNF, TORCS, StarCraft 2, BeamNG, Assetto Corsa, Gymnasium's
CarRacing, Rocket League, iRacing, Atari, ViZDoom, MineRL, and Gymnasium's classic-control
and MuJoCo suites all share
the same training loop today, and the explicit goal is to keep adding games.

This document covers:

- [Code of conduct](#code-of-conduct)
- [Ways to contribute](#ways-to-contribute)
- [Getting set up](#getting-set-up)
- [Running tests](#running-tests)
- [Project layout (the short version)](#project-layout-the-short-version)
- [Adding a new game](#adding-a-new-game)
- [Adding a new policy / algorithm](#adding-a-new-policy--algorithm)
- [Coding conventions](#coding-conventions)
- [Documentation conventions](#documentation-conventions)
- [Submitting a pull request](#submitting-a-pull-request)
- [Reporting bugs and proposing features](#reporting-bugs-and-proposing-features)
- [Issue labels](#issue-labels)
- [License](#license)

---

## Code of conduct

Be kind, be specific, assume good faith. We're a small project — disagreements
should be technical, not personal. Harassment, personal attacks, or
discriminatory language are not welcome and will get you removed from the
project.

---

## Ways to contribute

You don't have to write code to help:

- **Try a game integration** that already exists, file bugs about the
  rough edges, and share your training plots.
- **Improve documentation** — every `README.md` (root + `games/<name>/`)
  is fair game, and "this section confused me" is a real bug.
- **Propose a new game** in a GitHub issue using the shared issue
  template. Even if you can't implement it, a well-scoped proposal is
  often the hardest part.
- **Pick up a "good first issue"** — these are tagged in the
  [issue tracker](https://github.com/espenhk/gamer-ai/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
- **Tighten the framework** — e.g. add a new policy, a new analytics view,
  or improve the distributed coordinator.
- **Write tests** for areas the `tests/README.md` "what isn't tested"
  paragraphs admit are thin.

---

## Getting set up

### Prerequisites

- **Python 3.11+** and **Poetry** (≥ 1.7).
- A working `git`.
- Platform notes:
  - **TMNF** training is Windows-only (TMInterface attaches to the live
    game process). You can still work on the framework or other games
    from Linux / macOS.
  - **TORCS / SC2 / CarRacing / gym_classic / gym_mujoco** all work on Linux. SC2 has a
    headless Linux binary; CarRacing and gym_classic need no external binary
    at all (gym_classic's classic-control envs need only core `gymnasium`; gym_mujoco
    needs the pip-installable `gymnasium[mujoco]` wheel, no licence).
  - **BeamNG / Assetto Corsa** are Windows-only games but their Python
    wrappers can be imported (and unit-tested) anywhere.

### Clone and install

```bash
git clone https://github.com/espenhk/gamer-ai.git
cd gamer-ai

# Cross-platform dev install — enough to run the unit tests on any OS:
poetry install --with tmnf-test

# Add the game-specific groups you'll actually use:
poetry install --with tmnf-test,sc2          # Linux/macOS SC2 work
poetry install --with tmnf-test,torcs        # TORCS work
poetry install --with tmnf,tmnf-test         # full TMNF on Windows
```

On Linux/macOS `poetry install --with tmnf` no longer fails: `pywin32`,
`mss` and `tminterface` are skipped (`sys_platform == 'win32'` markers) while
`pandas`, `scipy`, `opencv-python`, `tensorboard` and `pygbx` still install.
The TMNF game itself only runs on Windows, so for unit-test work on any OS
`tmnf-test` is the lighter choice: it pulls only the cross-platform
dependencies the tests need.

### Smoke test

Run the same command CI runs so you don't get blocked by tests that need
optional binaries (TMInterface, SC2, Box2D):

```bash
PYTHONPATH=. poetry run python -m pytest tests/ \
    --ignore=tests/integration/
```

You should get a green run in well under a minute. The ignored top-level
files import `tminterface` (Windows-only); `tests/integration/` needs
either `gymnasium[box2d]` or the SC2 binary. On a fully-provisioned
Windows dev box you can drop the `--ignore` flags to run the full suite.

---

## Running tests

The CI pipelines under `.github/workflows/` are the source of truth.
Practically:

| Command | What it runs |
|---|---|
| `PYTHONPATH=. poetry run python -m pytest tests/ --ignore=tests/integration/` | Cross-platform unit-test suite — same set of files the `Tests / test` CI job runs. `tests/integration/` needs optional binaries and runs in `integration-tests.yml`; `test_env_termination.py` stubs `tminterface`, so it runs everywhere. |
| `poetry run python -m pytest tests/` | Full suite. Only green if you've installed the `tmnf` group on Windows **and** the integration extras (`gymnasium[box2d]`, SC2 binary). Skip this unless you're on a fully-provisioned dev box. |
| `poetry run python -m pytest tests/integration/ -m integration` | Integration tests on their own (need `gymnasium[box2d]` for CarRacing, the SC2 binary for SC2). |
| `poetry run python -m pytest tests/test_<area>.py -v` | Focus a single area. |
| `python main.py smoke --game car_racing --no-interrupt` | End-to-end smoke run that doesn't need any external binary. Great for spot-checking framework changes. |
| `python main.py smoke --game gym_classic --no-interrupt` | Same idea, lighter: CartPole needs only core `gymnasium` and finishes in seconds. |
| `python main.py smoke --game gym_mujoco --no-interrupt` | MuJoCo Hopper with SAC (needs `gymnasium[mujoco]` and `deep_rl`); about a minute on CPU at the master's 5 000-step budget. |
| `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install stable-baselines3 sb3-contrib && PYTHONPATH=. python -m pytest tests/test_sb3_policies.py` | SB3 policy tests. `test-framework` skips this file (no SB3 installed); the `test-sb3` CI job runs it whenever `framework/**`, the SB3 test files, `pyproject.toml`, `poetry.lock` or the workflow change. |

### Test-suite contract

`tests/README.md` documents every test (one line each, grouped by area)
plus per-area "what is and isn't tested" paragraphs. **When you add,
remove, or substantially change tests, update `tests/README.md` in the
same PR.** This is checked in review.

---

## Project layout (the short version)

```
gamer-ai/
├── main.py                 # Entry point — python main.py <experiment> [--game <name>]
├── framework/              # Game-agnostic training loop, base env, base policies, analytics
├── games/
│   ├── tmnf/               # Trackmania Nations Forever (primary)
│   ├── torcs/              # TORCS (open-source racing)
│   ├── sc2/                # StarCraft 2 (PySC2)
│   ├── beamng/             # BeamNG.drive
│   ├── assetto_corsa/      # Assetto Corsa
│   ├── car_racing/         # Gymnasium CarRacing-v3 (no binary)
│   ├── rocket_league/      # Rocket League (RLGym + Bakkesmod)
│   ├── iracing/            # iRacing (pyirsdk telemetry)
│   ├── gym_classic/        # Gymnasium classic control + LunarLander (no binary)
│   └── gym_mujoco/         # Gymnasium MuJoCo locomotion (SB3 policies)
├── distributed/            # HTTP coordinator + worker for multi-machine grid search
├── infrastructure/         # Terraform stack for Azure worker VMs
├── config/                 # Master training_params.yaml / reward_config.yaml templates
├── tests/                  # Pytest suite — see tests/README.md
├── README.md               # User-facing setup + run guide
├── CLAUDE.md               # Architecture-level docs (the source of truth for design)
└── CONTRIBUTING.md         # This file
```

The deep dive lives in `CLAUDE.md` (architecture, observation specs,
policy taxonomy, reward knobs, threading model). When user-visible
behaviour changes, update `README.md`; when architecture changes,
update `CLAUDE.md`.

---

## Adding a new game

A new game lives entirely under `games/<name>/` and plugs into the
framework through a single `GameAdapter`. The pattern is the same for
every game in the repo — `games/car_racing/` is the smallest reference
implementation; copy it as a starting point.

> **Read the protocol docs first.** Every framework-side seam you'll touch
> is documented one file per protocol under
> [`docs/framework/`](docs/framework/README.md) — `GameAdapter`,
> `GameSpec` / `RunConfig` / `ProbeSpec` / `WarmupSpec` / `PolicyExtras`,
> `BaseGameEnv`, `RewardCalculatorBase`, `BasePolicy`, and `ObsSpec`, each
> with a worked example. You should be able to read those end-to-end and
> write a `_template` adapter without opening any `games/<name>/` code.

### What you need to implement

| File | Role | Protocol doc |
|---|---|---|
| `games/<name>/adapter.py` | Implements `framework.game_adapter.GameAdapter`. Wires the game-specific objects below into the framework. Must expose `make_adapter()`. | [`game_adapter.md`](docs/framework/game_adapter.md), [`run_config.md`](docs/framework/run_config.md) |
| `games/<name>/env.py` | `BaseGameEnv` subclass (a `gymnasium.Env`). Resets the game, steps it, returns `(obs, reward, terminated, truncated, info)`. | [`base_env.md`](docs/framework/base_env.md) |
| `games/<name>/obs_spec.py` | Module-level `ObsSpec` describing the flat observation vector (names + scales). Used for normalisation, analytics labels, and weight-file migration. | [`obs_spec.md`](docs/framework/obs_spec.md) |
| `games/<name>/actions.py` | `DISCRETE_ACTIONS` — the list of discrete action tuples that tabular policies can pick from. | — |
| `games/<name>/reward.py` | `RewardCalculator` + `RewardConfig` for the game. | [`reward.md`](docs/framework/reward.md) |
| `games/<name>/analytics.py` | `save_experiment_results(...)` — at minimum produce a `results.md` and a reward-over-time plot. | — |
| `games/<name>/config/training_params.yaml` | Master training params copied into each new experiment. | — |
| `games/<name>/config/reward_config.yaml` | Master reward weights copied into each new experiment. | — |
| `games/<name>/config/gs_genetic.yaml` | Grid-search template for the `genetic` policy (copy from `games/_template/config/gs_genetic.yaml`). | — |
| `games/<name>/README.md` | Per-game user-facing README — install, run, obs/action/reward tables. | — |

Then register the adapter in `framework/game_adapter.GAME_ADAPTERS` and
add `<name>` to the `--game` choices in `main.py`.

### Step-by-step

1. **Open a new-game issue first** using the shared
   [issue template](.github/ISSUE_TEMPLATE/issue_template.md), so we can agree on scope
   before code lands. Keep the "New game proposal details" section and
   remove the rest.
2. **Copy the template** — `cp -r games/_template games/<name>` — and
   rename the placeholder classes.  The template has every required file
   with `NotImplementedError` stubs and fill-in-the-blanks comments.
   (You can also start from `games/car_racing/` if you prefer a working
   reference implementation.)
3. **Stand up `env.py`** so `env.reset()` / `env.step(action)` work
   against the real game. Keep imports of the game's SDK *inside*
   functions / methods, not at module top — Linux CI imports the
   module to run lazy unit tests, and a hard import of a Windows-only
   SDK breaks that. (See `games/assetto_corsa/clients/ac_client.py`
   for the pattern.)
4. **Pin the observation spec** in `obs_spec.py`. Every feature gets a
   name and a scale; the framework divides the raw value by the scale
   before handing it to a policy. Aim for normalised values roughly in
   `[-1, 1]`.
5. **Write `reward.py`** with a `RewardCalculator(reward_cfg, ...)` that
   exposes a `compute(state, prev_state)` (or similar) method. Default
   knobs go in `reward_config.yaml`.
6. **Hook up `adapter.py`** — fill in `experiment_dir`, `build_game_spec`,
   `build_probe`, `build_warmup`, `build_extras` as needed.
7. **Register** in `framework/game_adapter.py` and `main.py`.
8. **Add tests** under `tests/test_<name>_<area>.py`. The minimum set is:
   - `test_<name>_obs_spec.py` — round-trip a state through your obs
     extractor and check shapes / scales.
   - `test_<name>_reward.py` — feed canned state deltas through the
     reward calc and assert the expected signs.
   - `test_<name>_env.py` — instantiate `make_env()` with a mock client
     and step it a few times.
   - Update `tests/README.md` to describe each new test.
9. **Add a section** to your new `games/<name>/README.md` and link it
   from the root `README.md`'s `--game` table.
10. **Optionally** add an integration job to
    `.github/workflows/integration-tests.yml` if the game has a free,
    headless way to run end-to-end.

### What "done" looks like

- `python main.py smoke --game <name> --no-interrupt` finishes a short
  run without crashing.
- `poetry run python -m pytest tests/test_<name>_*.py -v` is green.
- `python grid_search.py games/<name>/config/gs_genetic.yaml --game <name>`
  parses the template and launches (at least one combo).
- Reward-over-time plot under
  `experiments/<name>/smoke/results/` shows non-trivial learning (even a
  flat curve is fine for the smoke run — we're checking the pipe, not
  the algorithm).

---

## Adding a new policy / algorithm

Policies live in `framework/policies.py` (game-agnostic) or under
`games/<name>/` (game-specific, e.g. `sc2_genetic`). Every policy
inherits from `BasePolicy` —
[`docs/framework/policies.md`](docs/framework/policies.md) documents the
full interface with a worked example. In short:

- `__call__(obs)` — pick an action given an observation vector (the
  "`act`" step).
- `update(...)` — for trainable online policies; no-op for hand-coded
  baselines and evolutionary policies.
- `save(path)` writes; loading happens through construction
  (`from_cfg` / the weights-file constructor argument) — there is no
  `load()` method.

Add the new `policy_type` string to the policy table in `docs/policies/README.md` (and its section to `docs/policies/hyperparameters.md`), update
the `README.md` policy table if it's game-agnostic, and ship at least
one test under `tests/test_<policy>_policy.py`.

---

## Coding conventions

- **Python 3.11+**, `from __future__ import annotations`, type hints on
  public functions.
- **Numpy-first**: pure numpy is preferred for new tabular / linear /
  small-network policies — keeps installs lean and CI fast.
- **No `print` for diagnostics** — use `logging.getLogger(__name__)`.
- **No dead code, no commented-out blocks, no TODO without an issue
  number**.
- **Comments**: write the *why*, not the *what*. Don't restate the code
  in prose. Only add a comment when a future reader would otherwise be
  surprised.
- **Imports**: heavy / OS-specific imports go inside the function that
  needs them, so cross-platform CI can import the module without
  pulling in `pywin32` / `tminterface` / `pysc2`.

### Pre-commit hooks

The repo ships a `.pre-commit-config.yaml` that runs **ruff** (lint +
auto-fix), **ruff format**, **mypy** (basic mode on `framework/` and `distributed/`), and a small set of cheap correctness hooks
(`check-yaml`, `check-merge-conflict`, `end-of-file-fixer`,
`trailing-whitespace`).

Set it up once after cloning:

```bash
pip install pre-commit
pre-commit install
```

After that, the hooks run automatically on every `git commit`. You can
also run them manually across the whole tree at any time:

```bash
pre-commit run --all-files
```

CI runs `pre-commit run --all-files` on every PR, so a green local run
means the CI pre-commit job will pass too.

---

## Documentation conventions

**Where docs live.** Per-game documentation lives in
`games/<name>/README.md` — that is the canonical, authoritative copy for
a game's install, config, observation/action/reward spaces, and supported
policies. Cross-game framework protocol docs (one page per seam a
contributor implements) live under `docs/framework/`. Do not add per-game
docs under `docs/`; there is no `docs/README_<GAME>.md` convention.

When you change code, ask which of these need to follow:

| Change | Update |
|---|---|
| Any user- or developer-visible change (new feature, new config key, breaking change, bug fix, dependency change) | `changelog.d/<number>-<slug>.md` — add one entry file ([format](changelog.d/README.md)) instead of editing `CHANGELOG.md` (direct edits are still accepted during the transition) |
| New / changed CLI flag, config key, or install step | `README.md` + relevant `games/<name>/README.md` |
| New training-loop semantics, observation features, or policy | `CLAUDE.md` |
| New / removed / substantially-changed tests | `tests/README.md` |
| New game | New `games/<name>/README.md` + entry in root `README.md` `--game` table |
| New infrastructure / terraform change | `infrastructure/README.md` |

PR review *will* push back if any of these are out of date.

---

## Submitting a pull request

1. **Branch off `main`** with a descriptive name —
   `add-rocket-league-game`, `fix-sc2-replay-overwrite`, etc.
2. **Make small, focused commits**. A bug fix and an unrelated refactor
   should be two PRs.
3. **Run the unit tests locally** before opening the PR, using the same
   command CI runs so you get the same result:
   ```bash
   PYTHONPATH=. poetry run python -m pytest tests/ \
       --ignore=tests/integration/
   ```
   If you have the optional game binaries / Box2D installed, drop the
   `--ignore` flag to also run `tests/integration/`.
4. **Open the PR against `main`**. Use the
   [PR template](.github/PULL_REQUEST_TEMPLATE.md), keep the section(s)
   that apply to your change, and delete the rest.
5. **CI gates**:
   - `Tests / test` (the unit-test workflow) runs on every PR.
   - `Integration Tests / car-racing` / `sc2` run after an approving
     review, and only if files in their watched paths changed.
6. **AI review is optional**. If you want an automated reviewer
   (e.g. `/ultrareview`) to run on your PR, request it in the PR
   conversation.
7. **Address review comments** in new commits (don't force-push over an
   in-progress review unless asked — it makes re-review harder).
8. **Squash on merge** — keep `main` linear.

### Cutting a release

The version of `gamer-ai` is the latest `vX.Y.Z` git tag, so every run can
be traced back to a known code state via the `code_version` field recorded
in `experiment_data.json`. Merging a PR tags `main` automatically: the
tag is the latest one plus the PR template's Patch (default), Minor or
Major checkbox. Nothing is committed to `main`.

To also move the changelog entries under a versioned heading, prepare a
release PR on a branch:

```bash
python scripts/release.py 0.2.0
```

The script updates `FALLBACK_VERSION` in `framework/version.py` and
promotes `## [Unreleased]` in `CHANGELOG.md` to
`## [0.2.0] - YYYY-MM-DD`, adding the `changelog.d/` entry files to it and
deleting them; commit (deletions included) and open a PR. Merging it tags exactly
`v0.2.0`. Follow
[SemVer](https://semver.org/): patch for bug fixes, minor for
backward-compatible features, major for breaking changes to configs,
weight-file format, or experiment data on disk.

### What the reviewer is looking for

- The change does what the issue / PR description says, and nothing
  more.
- New code has tests, and `tests/README.md` reflects them.
- Docs match the new behaviour.
- No accidental commits of secrets, large binaries, or experiment
  outputs.

---

## Reporting bugs and proposing features

Use the issue template. It has separate bug / feature / new-game
sections — keep what applies and delete the rest.

For open-ended "should we do X?" threads, prefer
[GitHub Discussions](https://github.com/espenhk/gamer-ai/discussions)
over an issue.

---

## Issue labels

Issues are triaged with a small canonical label set:

| Label | Meaning |
|---|---|
| `bug` / `enhancement` / `documentation` | Issue type |
| `good first issue` / `help wanted` | Contribution-friendly backlog items |
| `game-support` | New `games/<name>/` proposals and game-integration requests |
| `analytics` / `infrastructure` / `tooling` | Area ownership |

**`documentation` issues are never `good first issue`.** Keep the two
labels mutually exclusive: docs are the project's authoritative
description of itself, so doc work needs more project context than a
first contribution should carry. When triaging, never add
`good first issue` to a `documentation` issue, and drop it from any issue
that already has both.

If you're new here, start with issues labeled `good first issue`.

---

## License

By contributing you agree your contributions will be licensed under the
MIT License, the same license that covers the rest of the project (see
[LICENSE](LICENSE)).
