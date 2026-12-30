# TMNF headless on Linux (issue #559)

**Result: it works.** TrackMania Nations Forever with TMInterface 1.4.3 runs
unattended under Wine on a Linux machine with no GPU and no display, and
`python main.py smoke --game tmnf --no-interrupt` completes. No online account
is needed. Setup and use: [`games/tmnf/README.md`](../../games/tmnf/README.md#headless-linux-wine).

Tested in an Ubuntu 24.04 container: 4 CPUs, 15 GB RAM, root, Wine 9.0, Mesa
llvmpipe. The CPUs were shared with other jobs (load average 3 to 13), so read
the speeds as rough.

## How it fits together

| Piece | Choice | Why |
|---|---|---|
| Wine | `debootstrap` chroot in `/opt/tmnf-headless` | installing i386 Wine on the host removes packages on images whose patched libraries have no i386 build |
| Display | Xvfb at 640x480x24 | |
| Rendering | wined3d on llvmpipe, shader models capped at 0 | see below |
| Python | Windows CPython 3.11 (NuGet `python` package) in the same Wine prefix | the `tminterface` client uses a Windows named file mapping; native Linux Python cannot attach. No TCP bridge is needed |
| numpy | 1.26.4 | numpy 2.x was avoided (reported to crash Wine 9; not re-tested here) |

## Findings

- **Rendering cost decides everything.** At 1024x768 with the game's shaders
  the menus drew about 0.2 frames per second. At 640x480 with
  `MaxShaderModelVS/PS/GS = 0` in Wine's Direct3D registry key they drew 20 to
  27. Wine's HLSL compiler also fails on several of the game's shaders.
- **No online account.** First run asks about the network (Escape cancels and
  quits), then offers "Stay offline" and a local profile. Each later launch
  shows one or two dialogs, which `run.sh` clicks through.
- **The TMInterface console overlay stalls rendering**, so its `config.txt`
  closes it at startup.
- **Launch order matters.** A Python client that connects before the game is up
  creates the `TMInterface0` mapping itself, and the game then serves
  `TMInterface1`. `headless_load_map` waits for the mapping to exist.
- **Loading sometimes hangs** on "Please wait..." (a few launches in ten, seen
  three in a row once, cause unknown).
  `install.sh` and `run.sh` retry, up to five times.
- **Tracks load from the console**: `map "My Challenges/A03-Race.Challenge.Gbx"`,
  with the file in `Documents/TmForever/Tracks/Challenges/` before the game
  starts.
- Windows Python needs `PYTHONUTF8=1`: the config YAMLs contain non-ASCII
  characters and are opened without an encoding. The same may apply to native
  Windows.
- A game whose client was killed mid-call can stop responding. During a run,
  `run.sh` fails at once if the game exits. If it freezes, the env truncates the
  episode after 60 s and the next `reset()` raises after another 120 s.

## Speed

Game seconds per wall second, car driving on A03, the client answering every
tick. Each figure is one 10 s sample.

| Requested | Rendering off (`draw_game false`) | Rendering on + LIDAR (8 rays) |
|---|---|---|
| 1x | 1.4x | 1.4x |
| 2x | 2.5x | 2.5x |
| 5x | 5.0x | 5.1x |
| 10x | 7.7x | 8.6x |
| 20x | 11.1x | 16.3x |

Samples at 1x to 2x run above the requested speed, apparently the game
catching up after a stall. A repeat with rendering on and no LIDAR gave
between 0.4x and 9x, so host load swamps the difference between the columns.
What holds: up to about 5x is reached, above that the game may fall short.

One further sample is not in the table: a rendering-and-LIDAR run stalled, with
0.08x (8 ticks per second) at a requested 1x, and printed nothing after it. That
run captured the screen from inside the game's `on_run_step` callback, which
`env.py` does not do (it captures on the training thread), and the callback is the
likely cause, not confirmed. Plan for the possibility that a session slows to
near nothing: nothing here detects a game that is merely very slow.

These samples are why episodes must not be bounded by wall-clock time: at the
time of measuring, a slow game got shorter episodes in game time. `env.py` now
uses the race clock (#567).

CPU: the game used about 1.5 cores and the Python client about 1 (the
`tminterface` thread polls with `sleep(0)`). One training instance per 3 to 4
CPUs is a reasonable plan. Only one instance was tried.

## LIDAR

`mss` screen capture works under Wine and returns real frames: 2 to 4 ms per
call, about 4 ms while driving. The 8 ray values read 0.0 at the start line.
Whether that matches Windows was not checked, so **do not rely on LIDAR here
yet**; use `n_lidar_rays: 0`.

## SB3 policies: SAC under Wine (issue #575)

**Result: it works, in the same Wine Python, at a modest rate.** `sac` on A03
exits 0 through `run.sh`, takes gradient steps, writes its checkpoint and replay
buffer, and resumes from them (#488). Install with `install.sh --sb3`. The split
into a Wine client and a native Linux trainer was therefore not built.

### What Wine needed

| Problem | Fix |
|---|---|
| `torch` 2.14 and later import `VCRUNTIME140_THREADS.dll`, which Wine 9.0 lacks (`DLL load failed while importing _C`) | pin `torch==2.13.0`. The PyPI Windows wheel is CPU-only |
| torch's OpenMP runtime aborts: `GetNumaNodeProcessorMaskEx() failed` | `KMP_AFFINITY=disabled` |
| torch's default of 4 threads competes with the game | `OMP_NUM_THREADS=1` for the command |

One problem was not Wine's: the then-default ICM curiosity trained on raw
observations, went to NaN, and SAC crashed with
`Expected parameter loc ... found invalid values: nan` soon after
`learning_starts`. The cause is the metre offsets (lateral, vertical and the
three lookahead offsets, up to about 40 m here). Replaying recorded A03
transitions through ICM in native Python, 5 seeds: raw input turned non-finite
between steps 1071 and 1844; scaling only those offsets kept every seed finite;
scaling only `turning_rate` or only speed did not. TMNF now gives curiosity
observations divided by the `ObsSpec` scales.

The same runs showed that the `ObsSpec` scale of `turning_rate` was 65536, the
range of the steer input, while the observed value stays within [-1, 1] (at most
0.9995 over 4,000 recorded steps). Fixed in issue #595: the scale is now 1, and
the lateral lookahead scales grew with their distance. The measurements here
were taken with the old scales.

### Measured

Settings: `n_lidar_rays: 0`, `action_window_ticks: 5`, the default
`decision_offset_pct: 0.75`, 10 s episodes, `batch_size: 256`, default 2x256
networks, one gradient step per env step. 4 CPUs shared with other jobs (load
average 3 to 13), so read the rates as rough.

"Ticks per step" is the mean number of game ticks one env step covers. A policy
that keeps up gets states on ticks 0, 1 and 2 of each window, so steps of 1, 1
and 3 ticks: a mean of **1.67**, three decisions per window. A mean of 5 is one
decision per window; above 5, some windows reuse a stale action. "Achieved speed"
is game seconds per wall second, resets included.

| Run | requested speed | achieved speed | env steps/s | ticks per step |
|---|---|---|---|---|
| `genetic`, population 10 | 5.0 | 5.0 | 293 | 1.7 |
| `sac`, 4 torch threads (two runs) | 5.0 | 2.6 to 2.9 | 6.4 to 6.8 | 39 to 43 |
| `sac`, 1 torch thread (four runs) | 5.0 | 1.1 to 3.0 | 20 to 30 | 3.8 to 15 |
| `sac`, 1 torch thread (one run, load under 5) | 1.0 | 1.3 | 28 | 4.6 |

- SAC takes one gradient update per env step, so updates/s equals steps/s once
  past `learning_starts`. Confirmed from the checkpoint: 6000 updates after 6500
  steps with `learning_starts: 500`, 12000 after 12500.
- So SAC at 4 to 5 ticks per step gets about a third of the steps per game second
  that `genetic` gets.
- Requested speed 1.0 against 5.0 in one game launch (the PR review of #582, on
  2 cores, 1,500 steps with updates each):

  | requested speed | achieved speed | env steps/s | ticks per step: mean, p99, max |
  |---|---|---|---|
  | 1.0 | 0.90 | 23.7 | 3.80, 23, 70 |
  | 5.0 | 0.84 | 22.6 | 3.71, 10, 39 |

  With updates running the game is held back whatever is requested, so
  `speed: 5.0` is not reached, and asking for 1.0 changed neither rate nor
  timing. Speeds below 1.0 were not tried.
- Resume: a second invocation loaded the model and the replay buffer and carried
  on from the saved step count.
- Benchmark in Wine with no game, at load about 10: one SAC update took 10 ms
  with 1 thread and 20 ms with 4; a Python thread polling like the
  `tminterface` client added about 30%.
- The load hang can be much worse than noted above. 22 of 32 launches in these
  runs failed to reach a race, mostly on "Please wait...", and two runs failed
  all five attempts (the last 9 of 10 at load 13 to 17). In the
  review, 15 of 18 failed, mostly while another game instance ran on the machine,
  and two `run.sh` calls failed all five; one screenshot showed the 3D background
  with no dialog, so there may be more than one kind of hang. The hang is before
  the trainer (and torch) starts. An unattended run needs `run.sh` repeated, as
  `long_run.py` does.

### Limitation for learning: irregular step length

One env step covers a varying amount of game time (single steps of several tens
of ticks occur), while SAC discounts with a fixed `gamma` per step, the
observation holds no step duration, and the per-tick reward terms scale with the
number of ticks. The replay buffer therefore mixes transitions of different
lengths. This may hurt learning; the effect is not measured, and #489 depends on
it. Options, none implemented or tested:

- Update at the end of each episode instead of after every step. Not available
  from the config today: `gradient_steps` is not in `SACPolicy._ALGO_PARAMS`,
  and a YAML list for `train_freq` is not the tuple SB3 checks for.
- Pause the game during updates. Needs new code in the TMNF client.
- Cheaper updates through `batch_size` or `hidden_sizes`, which are accepted
  parameters. How far that shortens the long steps is unknown.

### Assumed or not measured

- Extrapolation: at 20 to 30 steps/s, the 3M steps of `gs_sac_long_horizon.yaml`
  would take 28 to 42 hours. This assumes the same step cost with 16 LIDAR rays,
  a 750,000-transition buffer and hours of uptime, none of which were run. That
  config also asks for 16 LIDAR rays and `speed: 10.0`; neither suits this setup.
- That the split-process route would not be much faster: the update is CPU-bound
  work that would cost about the same on the same cores natively. Native Linux
  torch was not installed or timed. A split would pay off only together with an
  asynchronous learner, which SB3 does not provide.
- Learning quality. The runs were a few thousand steps; nothing is known about
  whether SAC learns to drive here.
- Memory and stability over hours.
- `td3`, `ppo`, `a2c`, `qr_dqn` and `recurrent_ppo` under Wine.

## Download hosts

| Host | What |
|---|---|
| `nadeo-download.cdn.ubi.com` | TMNF installer |
| `donadigo.com` | TMInterface 1.4.3 installer |
| `api.nuget.org` | Windows CPython |
| `pypi.org`, `files.pythonhosted.org` | Python packages |
| `archive.ubuntu.com` | chroot and Wine packages |

The installers and the Python package are pinned by SHA-256. No game file,
installer or profile is committed.

The TMInterface GitHub release URL that `setup_and_run.ps1` used returns 404;
it now points at `donadigo.com`.

## `setup_and_run.ps1` on Windows (unverified)

Only the download URL, checksum and TMInterface flags were changed, and nothing
was run on Windows. Two points are open:

- The script installs TMInterface into `%USERPROFILE%\TMInterface`, while
  `install.sh` installs it into the game folder, where it replaces
  `TmForever.exe`. Whether a separate folder gives a working setup is unverified.
- `Install-TMNF` passes NSIS flags (`/S /D=`) to the TMNF installer, which is a
  7-Zip self-extractor around an Inno Setup installer (`/VERYSILENT /DIR=`). Its
  silent install probably does not work as written. This was already so before.

## Licence

The installer's end user licence (Ubisoft/Nadeo) grants use of one copy, on
one computer at a time, for personal non-commercial use, and forbids modifying
or reverse engineering the program. No clause naming bots or automation was
found. TMInterface replaces `TmForever.exe` with its own build (keeping a
backup), here as on Windows. The silent install accepts both licences for
whoever runs `install.sh`, and running a container copy at the same time as a
PC copy is something the owner should decide on.

## Not tried

- SB3 policies other than `sac` under Wine, and SAC runs longer than a few
  minutes.
- Runs longer than a few minutes, so memory and stability over hours are
  unknown.
- `scripts/long_run.py` over hours. Short chunks work, with the harness on the
  host and `--runner scripts/tmnf_headless/run.sh`
  ([runbook](../long_runs.md#tmnf-on-headless-linux)).
- Tracks other than A03, several instances at once, and a fresh session built
  from an environment setup script.

## Related decisions

Run snapshots will be stored in this repository. A separate TMInterface 2.2+
install on Windows is acceptable for regenerating ghosts.
