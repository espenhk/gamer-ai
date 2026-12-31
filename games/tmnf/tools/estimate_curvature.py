"""
Offline script: estimate the car's path curvature at full steer, by speed, from
the steering inputs and ghost positions of replays.  It is the source of the
table behind ``SimplePolicy``'s heading gain (issue #609, see the TMNF README).

Needs ``pygbx``.  From the repository root:

    python -m games.tmnf.tools.estimate_curvature
    python -m games.tmnf.tools.estimate_curvature --window 6

Method: ghost positions are 100 ms apart.  Each replay is cut into
non-overlapping windows; a window's curvature is its change of heading (of the
horizontal displacement) over its length, and its duty is the mean steer input
(-1 left, +1 right; keyboard taps) starting 50 ms after the window starts.
Windows that are nearly airborne or standing still are dropped.  Per speed bin,
curvature is regressed on duty through the origin over windows with
|duty| > 0.15; the slope is the curvature at full steer.  Very few windows are
near full steer, so this extrapolates, and the slopes move with the window
length (mostly upwards with longer windows).
"""

import argparse
from pathlib import Path

import numpy as np

REPLAYS = Path(__file__).resolve().parents[1] / "replays"
SPEED_BINS = [(8, 20), (20, 30), (30, 40), (40, 50), (50, 90)]  # m/s


def windows(gbx_path: Path, size: int) -> list[tuple[float, float, float]]:
    """Return (speed m/s, steer duty, curvature 1/m, + = right) per window."""
    from pygbx import Gbx, GbxType

    ghost = Gbx(str(gbx_path)).get_class_by_id(GbxType.CTN_GHOST)
    positions = np.array([[r.position.x, r.position.y, r.position.z] for r in ghost.records])
    speed = np.exp(np.array([r.speed for r in ghost.records]) / 1000.0)
    events = ghost.control_entries
    start = next(e.time for e in events if e.event_name == "_FakeIsRaceRunning")

    steer = np.zeros(len(ghost.records) * 100)  # one value per ms
    for name, sign in (("SteerRight", 1.0), ("SteerLeft", -1.0)):
        pressed = None
        for event in (e for e in events if e.event_name == name):
            t = max(0, event.time - start)
            if event.enabled and pressed is None:
                pressed = t
            elif not event.enabled and pressed is not None:
                steer[pressed:t] += sign
                pressed = None
        if pressed is not None:
            steer[pressed:] += sign

    step = np.diff(positions, axis=0)
    heading = np.unwrap(np.arctan2(step[:, 0], step[:, 2]))
    length = np.linalg.norm(step[:, [0, 2]], axis=1)
    rows = []
    for k in range(3, len(heading) - size, size):
        distance = length[k : k + size].sum()
        vertical = np.abs(np.diff(positions[k : k + size + 2, 1], 2)).max()
        if distance < 0.8 * size or vertical > 0.25:
            continue
        duty = steer[k * 100 + 50 : (k + size) * 100 + 50].mean()
        rows.append((speed[k : k + size].mean(), duty, -(heading[k + size] - heading[k]) / distance))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", type=int, default=3, help="window length in 100 ms samples (default 3)")
    args = parser.parse_args()

    rows = np.array([row for path in sorted(REPLAYS.glob("*.Gbx")) for row in windows(path, args.window)])
    speed, duty, curvature = rows.T
    print(f"{len(rows)} windows, {int((np.abs(duty) > 0.7).sum())} with |duty| > 0.7")
    for low, high in SPEED_BINS:
        mask = (speed >= low) & (speed < high) & (np.abs(duty) > 0.15)
        slope = (duty[mask] * curvature[mask]).sum() / (duty[mask] ** 2).sum()
        print(f"{low}-{high} m/s: {slope:.4f} 1/m at full steer (n={mask.sum()})")


if __name__ == "__main__":
    main()
