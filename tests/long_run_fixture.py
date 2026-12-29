"""Synthetic long-run ``ExperimentData`` for the TMNF analytics tests.

A deterministic (seeded) stand-in for a long training run on a real TMNF
centerline: progress grows along a sigmoid, crashes give way to timeouts and
then finishes, finish times appear late and improve, and every
``trace_every``-th episode carries a sampled trajectory and speed trace.

Also usable as a script to render the full report for eyeballing::

    PYTHONPATH=. python tests/long_run_fixture.py OUT_DIR [N_EPISODES]
"""

from __future__ import annotations

import os
import sys

import numpy as np
import yaml

from framework.analytics import ExperimentData, GreedySimResult, RunTrace

_TRACKS = os.path.join(os.path.dirname(__file__), "..", "games", "tmnf", "tracks")


def make_long_run(
    n_episodes: int = 20_000,
    *,
    track: str = "a03",
    trace_every: int = 25,
    seed: int = 0,
    respawn_share: float = 0.9,
    weights_file: str = "missing_weights.yaml",
    reward_config_file: str = "missing_reward_config.yaml",
) -> ExperimentData:
    """Build an ``ExperimentData`` with *n_episodes* greedy sims."""
    rng = np.random.default_rng(seed)
    line = np.load(os.path.join(_TRACKS, f"{track}.npy"))
    xz = line[:, [0, 2]].astype(float)
    tangent = np.gradient(xz, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    curvature = np.abs(np.gradient(np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))))
    curvature = np.convolve(curvature, np.ones(25) / 25, mode="same")
    corner = curvature / (curvature.max() + 1e-9)
    frac = np.linspace(0.0, 1.0, len(xz))
    length_m = float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum())

    sims: list[GreedySimResult] = []
    best_reward = -np.inf
    for i in range(n_episodes):
        t = i / max(1, n_episodes - 1)
        skill = 1.0 / (1.0 + np.exp(-(t - 0.4) * 9.0))
        progress = float(np.clip(rng.beta(1.5 + 12 * skill, 1.2 + 6 * (1 - skill)) * (0.15 + 1.1 * skill), 0.0, 1.0))
        finished = bool(progress > 0.97 and skill > 0.55)
        if finished:
            progress = 1.0
            reason = "finish"
        else:
            probs = np.array([0.55 * (1 - skill) + 0.1, 0.2 * (1 - skill), 0.15, 0.15 + 0.5 * skill])
            reason = str(rng.choice(["crash", "hard_crash", "no_progress", "timeout"], p=probs / probs.sum()))
        speed_ms = 14.0 + 38.0 * skill
        duration = max(2.0, progress * length_m / speed_ms * float(rng.normal(1.0, 0.04)))
        finish_time = float(duration) if finished else None
        final_progress = progress
        laps = 0
        if finished and rng.random() < respawn_share:
            # TMNF auto-respawns on a finish: the episode drives on into a second
            # lap and ends some other way, with the lap counted.
            laps = 1
            final_progress = float(rng.uniform(0.05, 0.9))
            reason = str(rng.choice(["crash", "timeout", "no_progress"]))
            duration += final_progress * length_m / speed_ms
        steps = int(duration * 10)
        reward = float(1000.0 * progress + (400.0 - 4.0 * duration if finished else -80.0) + rng.normal(0, 40))
        improved = reward > best_reward
        best_reward = max(best_reward, reward)

        trace = None
        if i % trace_every == 0 or improved:
            stop = max(3, int(progress * (len(xz) - 1)))
            idx = np.arange(0, stop, 4)
            if laps:
                idx = np.concatenate([idx, np.arange(0, max(3, int(final_progress * (len(xz) - 1))), 4)])
            wobble = np.convolve(rng.normal(0, 1, len(idx) + 8), np.ones(9) / 9, mode="valid")
            pos = xz[idx] + normal[idx] * (wobble * (14.0 * (1 - skill) + 2.0))[:, None]
            speed = np.clip(
                speed_ms * (1.0 - (0.55 - 0.3 * skill) * corner[idx]) * np.clip(frac[idx] * 12 + 0.25, 0, 1)
                + rng.normal(0, 1.5, len(idx)),
                1.0,
                None,
            )
            trace = RunTrace(
                pos_x=pos[:, 0].tolist(),
                pos_z=pos[:, 1].tolist(),
                throttle_state=[],
                total_reward=reward,
                track_progress=final_progress,
                finished=finished,
                speed_trace=speed.tolist(),
            )
        sims.append(
            GreedySimResult(
                sim=i + 1,
                reward=reward,
                improved=improved,
                throttle_counts=[
                    int(steps * 0.05),
                    int(steps * (0.4 - 0.3 * skill)),
                    int(steps * (0.55 + 0.3 * skill)),
                ],
                total_steps=steps,
                trace=trace,
                final_track_progress=final_progress,
                laps_completed=laps,
                termination_reason=reason,
                finish_time_s=finish_time,
                game_extras={"finish_time_clock": "race"} if finished else None,
                mean_abs_lateral_offset=float(abs(rng.normal(6 * (1 - skill) + 1.2, 0.5))),
                reward_components={
                    "progress": 1000.0 * progress,
                    "centerline": -float(abs(rng.normal(120 * (1 - skill) + 20, 10))),
                    "speed": 3.0 * speed_ms * progress,
                },
            )
        )

    total_s = float(sum(s.total_steps for s in sims) * 0.11)
    return ExperimentData(
        experiment_name=f"synthetic_sac_{track}",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file=weights_file,
        reward_config_file=reward_config_file,
        training_params={"policy_type": "sac", "n_sims": n_episodes, "speed": 10.0},
        timings={
            "start": "2026-01-01 00:00:00",
            "end": "2026-01-03 00:00:00",
            "total_s": total_s,
            "greedy_s": total_s,
        },
        track=track,
    )


def main() -> None:
    from games.tmnf.analytics import save_experiment_results

    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000
    os.makedirs(out, exist_ok=True)
    reward_cfg = os.path.join(out, "reward_config.yaml")
    with open(reward_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump({"progress_weight": 1000.0}, f)
    data = make_long_run(n, reward_config_file=reward_cfg)
    save_experiment_results(data, out)


if __name__ == "__main__":
    main()
