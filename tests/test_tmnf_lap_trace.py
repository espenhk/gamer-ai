"""Controls and sample times in TMNF traces, and the best-lap race trace (issue #723). No game needed."""

import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import make_state_data

# Imported first: it stubs the Windows-only TMNF dependencies.
from test_tmnf_recording import _make_env

from distributed.protocol import experiment_from_dict
from framework import sb3_support
from framework.analytics import ExperimentData, GreedySimResult, RunTrace
from framework.training import _run_episode
from games.tmnf import lap_trace
from games.tmnf.recording import EpisodeRecord, EpisodeWriter, RaceRecord, RecordingConfig
from games.tmnf.track import Centerline

# A straight track towards +z: 200 m, one point every 2 m.
_LINE = np.column_stack([np.zeros(101), np.arange(0.0, 202.0, 2.0)])

# [steer, accel, brake] and what the game is driven with.
_ACTIONS = [
    (np.array([0.5, 0.9, 0.2], dtype=np.float32), (1, 0, 0.5)),
    (np.array([-2.0, 0.4, 0.5], dtype=np.float32), (0, 1, -1.0)),
    (np.array([0.0, 0.5, 1.0], dtype=np.float32), (1, 1, 0.0)),
]


@pytest.mark.parametrize("window", [1, 3])
def test_env_reports_the_inputs_the_game_is_driven_with(window):
    with tempfile.TemporaryDirectory() as tmp:
        env, game = _make_env(tmp, window=window)
        env.reset()
        for action, _ in _ACTIONS:
            env._client.set_action(action)
            for _ in range(window):
                game.tick()
            _, _, _, _, info = env.step(action)
            accel, brake, steer = info["applied_inputs"]
            # The state the sample was taken from already has these inputs set.
            assert (bool(accel), bool(brake)) == tuple(game.input[:2])
            assert steer == pytest.approx(game.input[2] / 65536, abs=0.006)
            assert info["race_time_ms"] % 10 == 0
        assert info["applied_inputs"] == _ACTIONS[-1][1]


def _info(i: int, action_index: int, **extra) -> dict:
    return {
        "pos_x": float(i),
        "pos_z": 0.0,
        "speed_ms": 10.0,
        "race_time_ms": 100 * i,
        "applied_inputs": _ACTIONS[action_index][1],
        **extra,
    }


def _sim(index: int, improved: bool = False, finish: float | None = None) -> GreedySimResult:
    return GreedySimResult(
        sim=index,
        reward=1.0,
        improved=improved,
        throttle_counts=[0, 0, 0],
        total_steps=4,
        finish_time_s=finish,
    )


def _episode(sampler, sim: GreedySimResult, infos: list) -> None:
    for info in infos:
        sampler.step(0, info)
    sampler.finish(0, sim, infos[-1])


def test_sb3_trace_holds_the_controls_and_times_of_the_sampled_steps():
    sampler = sb3_support._TraceSampler()
    sim = _sim(0)
    _episode(sampler, sim, [_info(i, i % 3) for i in range(1, 6)])

    assert sim.throttle_counts == [2, 0, 3]  # every step: brake, coast, accel
    assert sim.trace.pos_x == [2.0, 4.0]
    assert sim.trace.time_ms == [200, 400]
    assert sim.trace.throttle_state == [_ACTIONS[2][1], _ACTIONS[1][1]]
    assert sim.trace.throttle_every == 2
    assert not sampler._buffers  # cleared at the episode end

    # The next episode starts from nothing.
    again = _sim(1, improved=True)
    _episode(sampler, again, [_info(i, 0) for i in range(1, 3)])
    assert again.throttle_counts == [0, 0, 2]
    assert again.trace.time_ms == [200]


def test_sb3_trace_without_the_hooks_records_nothing_extra():
    sampler = sb3_support._TraceSampler()
    sim = _sim(0)
    _episode(sampler, sim, [{"pos_x": 1.0, "speed_ms": 2.0}] * 4)
    assert sim.throttle_counts == [0, 0, 0]
    assert (sim.trace.throttle_state, sim.trace.time_ms, sim.trace.throttle_every) == ([], [], 1)


def test_sb3_thinning_keeps_the_first_and_fastest_lap(monkeypatch):
    monkeypatch.setattr(sb3_support, "_MAX_SB3_TRACES", 5)
    sampler = sb3_support._TraceSampler()
    times = {7: 30.0, 11: 20.0, 23: 25.0}
    sims = [_sim(i, finish=times.get(i)) for i in range(200)]
    for sim in sims:
        _episode(sampler, sim, [_info(i, 0) for i in range(1, 3)])
    held = [s.sim for s in sims if s.trace is not None]
    assert 7 in held and 11 in held and 23 not in held
    assert len(held) <= 5 + 2


def test_framework_loop_records_sample_times_and_leaves_the_controls_alone():
    class _Env:
        n = 0

        def step(self, action):
            self.n += 1
            return np.zeros(2), 0.0, self.n >= 5, False, {"pos_x": 1.0, "race_time_ms": 10 * self.n}

    class _Policy:
        def __call__(self, obs):
            return np.array([0.3, 0.8, 0.1])

        def on_episode_start(self, **kwargs):
            pass

        def update(self, *args, **kwargs):
            pass

    trace = _run_episode(_Env(), _Policy(), np.zeros(2)).trace
    assert trace.time_ms == [20, 40]
    assert len(trace.throttle_state) == 5  # still one per step
    assert trace.throttle_every == 1


def _data(sims: list) -> ExperimentData:
    return ExperimentData(
        experiment_name="run",
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=sims,
        probe_floor=None,
        weights_file="policy_weights.yaml",
        reward_config_file="",
        training_params={},
        timings={},
        track="a03_centerline",
    )


def test_old_saved_data_loads_and_new_fields_survive_a_round_trip():
    old = {"pos_x": [1.0], "pos_z": [2.0], "throttle_state": [], "total_reward": 3.0}
    assert RunTrace(**old).time_ms == []
    trace = RunTrace(**old, time_ms=[10], throttle_every=2)
    sim = dataclasses.replace(_sim(0), trace=trace)
    saved = json.loads(json.dumps(dataclasses.asdict(_data([sim]))))
    # As dicts: test_analytics_no_matplotlib re-imports framework.analytics, after which
    # the loaders build another RunTrace class than the one imported here.
    for loaded in (experiment_from_dict(saved).greedy_sims[0], GreedySimResult.from_dict(saved["greedy_sims"][0])):
        assert dataclasses.asdict(loaded.trace) == dataclasses.asdict(trace)


# ---------------------------------------------------------------------------
# Laps
# ---------------------------------------------------------------------------


def _two_lap_trace(**kwargs) -> RunTrace:
    """A lap at 20 m/s, a respawn, a faster lap at 40 m/s, then a crash; x = -1 is 1 m right."""
    slow = np.arange(0.0, 200.0, 4.0)  # ends at 196 m: 98%
    fast = np.arange(0.0, 200.0, 8.0)  # ends at 192 m: the finish sample is the respawn
    part = np.arange(0.0, 60.0, 8.0)
    z = np.concatenate([slow, fast, part])
    times = np.concatenate([slow / 20, fast / 40, part / 40]) * 1000
    return RunTrace(
        pos_x=[-1.0] * len(z),
        pos_z=z.tolist(),
        throttle_state=[(1, 0, 0.25)] * len(z),
        total_reward=0.0,
        speed_trace=[20.0] * len(slow) + [40.0] * (len(fast) + len(part)),
        time_ms=times.astype(int).tolist(),
        throttle_every=2,
        **kwargs,
    )


def test_laps_are_cut_at_the_finish_and_timed():
    sim = dataclasses.replace(_sim(3, finish=4.9), trace=_two_lap_trace())
    best, first = lap_trace.laps_from_sims([_sim(0), sim], _LINE)

    assert (best.lap_time_s, best.exact_time, best.derived_timing) == (4.9, True, False)
    assert best.distance[-1] == pytest.approx(192.0)
    assert first.distance[-1] == pytest.approx(196.0)
    assert first.label == "about 9.8 s"  # the sim's time belongs to the faster lap
    assert best.offset == pytest.approx(1.0)  # + is right
    assert best.controls[0].tolist() == [0.25, 1.0, 0.0]  # steer, accel, brake


def test_a_finish_without_a_respawn_ends_the_lap_at_98_percent():
    z = np.arange(0.0, 202.0, 2.0)
    trace = RunTrace(
        pos_x=[0.0] * len(z), pos_z=z.tolist(), throttle_state=[], total_reward=0.0, speed_trace=[20.0] * len(z)
    )
    sim = dataclasses.replace(_sim(1, finish=9.8), trace=trace)
    best, _ = lap_trace.laps_from_sims([sim], _LINE)
    assert best.distance[-1] == pytest.approx(196.0)
    assert best.derived_timing and best.controls is None
    assert best.time_s[-1] == pytest.approx(9.8)


@pytest.mark.parametrize("reason", ["no_progress", "timeout"])
def test_a_last_race_that_did_not_finish_is_not_a_lap(reason):
    """Lap 1 finished; lap 2 passes 98% beside the gate and the episode ends otherwise."""
    slow, beside = np.arange(0.0, 200.0, 4.0), np.arange(0.0, 202.0, 2.0)
    trace = RunTrace(
        pos_x=[0.0] * len(slow) + [20.0 if z > 150 else 0.0 for z in beside],
        pos_z=[*slow.tolist(), *beside.tolist()],
        throttle_state=[],
        total_reward=0.0,
        speed_trace=[20.0] * (len(slow) + len(beside)),
        time_ms=[int(z * 50) for z in slow] + [int(z * 50) for z in beside],
    )
    sim = dataclasses.replace(_sim(1, finish=9.9), trace=trace, termination_reason=reason)
    (lap,) = lap_trace._trace_laps(sim, _LINE)
    assert lap.distance[-1] == pytest.approx(196.0) and np.abs(lap.offset).max() < 1.0
    best, _ = lap_trace.laps_from_sims([sim], _LINE)
    assert np.abs(best.offset).max() < 1.0


def test_a_last_race_that_ended_in_a_finish_is_a_lap_wherever_the_line_is():
    slow, last = np.arange(0.0, 200.0, 4.0), np.arange(0.0, 194.0, 2.0)  # the second line is at 96%
    trace = RunTrace(
        pos_x=[0.0] * (len(slow) + len(last)),
        pos_z=[*slow.tolist(), *last.tolist()],
        throttle_state=[],
        total_reward=0.0,
        speed_trace=[20.0] * (len(slow) + len(last)),
        time_ms=[int(z * 50) for z in slow] + [int(z * 50) for z in last],
    )
    sim = dataclasses.replace(_sim(1, finish=9.6), trace=trace, termination_reason="finish")
    first, second = lap_trace._trace_laps(sim, _LINE)
    assert second.distance[-1] == pytest.approx(192.0)


def test_an_unfinished_episode_is_not_a_lap():
    sim = dataclasses.replace(_sim(1), trace=_two_lap_trace())
    assert lap_trace.laps_from_sims([sim], _LINE) is None


def test_per_step_controls_of_the_framework_loops_are_thresholded():
    trace = RunTrace(
        pos_x=[0.0, 0.0],
        pos_z=[0.0, 1.0],
        throttle_state=[(0.0, 0.0, 0.0), (0.7, 0.2, -3.0), (0.0, 0.0, 0.0), (0.4, 0.9, 0.5)],
        total_reward=0.0,
    )
    assert lap_trace._trace_controls(trace, 2).tolist() == [[-1.0, 1.0, 0.0], [0.5, 0.0, 1.0]]


@pytest.mark.parametrize("x", [-3.0, 3.0])
def test_offset_sign_matches_the_env(tmp_path, x):
    np.save(tmp_path / "line.npy", np.column_stack([_LINE[:, 0], np.zeros(101), _LINE[:, 1]]))
    env_offset = Centerline(str(tmp_path / "line.npy")).project(make_state_data(position=(x, 0.0, 51.0)).position)[1]
    _, offset = lap_trace.project(_LINE, np.array([x]), np.array([51.0]))
    assert offset[0] == pytest.approx(env_offset)


def test_recorded_lap_has_the_script_inputs(tmp_path):
    trace = [[t, 0.0, 0.0, t / 50, 1, 0, 0, 0, 20.0] for t in range(0, 10_001, 100)]
    race = RaceRecord(
        script="0 press up\n250 steer -32768\n300 steer 0\n5000 press down\n",
        end_time_ms=9800,
        finished=True,
        finish_time_ms=9800,
        trace=trace,
    )
    writer = EpisodeWriter(tmp_path, RecordingConfig(every_n_episodes=1))
    writer.add(EpisodeRecord(0, 0, 0, 1.0, 1.0, 9800, "finish", "a03_centerline", "v", 10.0, 1, [race]), 10)

    best, first = lap_trace.laps_from_recording(str(tmp_path), _LINE)
    assert best.lap_time_s == first.lap_time_s == 9.8
    tap = best.time_s.tolist().index(0.25)  # shorter than the trace interval, still there
    assert best.controls[tap].tolist() == [-0.5, 1.0, 0.0]
    assert best.controls[-1].tolist() == [0.0, 1.0, 1.0]

    written = lap_trace.plot_recording(str(tmp_path), centerline=_LINE)
    assert written == str(tmp_path / lap_trace.PLOT_NAME)
    assert Path(written).stat().st_size > 0


def test_figure_from_training_data(tmp_path):
    assert not lap_trace.plot_best_lap_trace(_data([]), str(tmp_path))
    line = lap_trace.load_centerline("a03_centerline")
    idx = np.arange(0, len(line), 3)
    trace = RunTrace(
        pos_x=line[idx, 0].tolist(),
        pos_z=line[idx, 1].tolist(),
        throttle_state=[(1, 0, 0.0)] * len(idx),
        total_reward=0.0,
        speed_trace=[50.0] * len(idx),
        time_ms=(idx * 40).tolist(),
        throttle_every=2,
    )
    untraced = _sim(0, finish=10.0)
    sims = [untraced, dataclasses.replace(_sim(1, finish=30.0), trace=trace)]
    titles = []
    real = lap_trace.plot_lap_trace

    def _spy(*args):
        titles.append(args[5])
        real(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lap_trace, "plot_lap_trace", _spy)
        assert lap_trace.plot_best_lap_trace(_data(sims), str(tmp_path))
    assert "10.00 s" in titles[0]  # the faster lap has no trace, and the figure says so
    assert (tmp_path / lap_trace.PLOT_NAME).stat().st_size > 0
