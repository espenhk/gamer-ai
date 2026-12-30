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

- SB3 / torch policies under Wine (`--with deep_rl`); only the numpy policies
  were run.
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
