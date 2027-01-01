"""Start StarCraft II once and play a few steps of MoveToBeacon (install.sh).

Goes through ``games.sc2.env.make_env``, the environment training runs use.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from games.sc2.actions import WARMUP_ACTION
from games.sc2.env import make_env

STEPS = 5


def main() -> None:
    with tempfile.TemporaryDirectory() as experiment_dir:
        env = make_env(
            experiment_dir,
            map_name="MoveToBeacon",
            step_mul=8,
            agent_race="terran",
            max_episode_time_s=60.0,
            obs_spec_preset="minigame",
        )
        try:
            obs, _ = env.reset()
            for _ in range(STEPS):
                obs = env.step(WARMUP_ACTION)[0]
        finally:
            env.close()
    print(f"played {STEPS} steps of MoveToBeacon, observation shape {obs.shape}")


if __name__ == "__main__":
    main()
