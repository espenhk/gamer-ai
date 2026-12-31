"""Tests for games.sc2.map_access_gate — cross-process SC2 map-access serialiser.

Covers issue #254: each call to ``acquire_map_access_slot`` must block
until at least ``gap_s`` seconds have elapsed since the previous grant,
so concurrent PySC2 workers don't race on the same ``.SC2Map`` file.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import pytest

from games.sc2.map_access_gate import (
    DEFAULT_GAP_S,
    acquire_map_access_slot,
)


@pytest.fixture
def lock_path(tmp_path):
    return str(tmp_path / "sc2-map-access.lock")


class TestSingleProcess:
    def test_first_call_returns_zero_wait(self, lock_path):
        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        assert wait == 0.0
        assert sleeps == []
        with open(lock_path) as f:
            assert float(f.read().strip()) == 1000.0

    def test_second_call_within_gap_waits_remainder(self, lock_path):
        # Pre-seed last access timestamp
        with open(lock_path, "w") as f:
            f.write("1000.0\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1002.0,  # 2s after last access
        )
        assert wait == pytest.approx(3.0)
        assert sleeps == [pytest.approx(3.0)]

    def test_second_call_after_gap_no_wait(self, lock_path):
        with open(lock_path, "w") as f:
            f.write("1000.0\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1010.0,
        )
        assert wait == 0.0
        assert sleeps == []
        with open(lock_path) as f:
            assert float(f.read().strip()) == 1010.0

    def test_gap_zero_short_circuits_without_io(self, tmp_path, lock_path):
        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=0.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
        )
        assert wait == 0.0
        assert sleeps == []
        # File should not have been touched.
        assert not os.path.exists(lock_path)

    def test_negative_gap_treated_as_disabled(self, lock_path):
        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=-1.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
        )
        assert wait == 0.0
        assert sleeps == []
        assert not os.path.exists(lock_path)

    def test_corrupt_timestamp_treated_as_no_prior_access(self, lock_path):
        with open(lock_path, "w") as f:
            f.write("not-a-number\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        assert wait == 0.0
        assert sleeps == []

    def test_empty_lock_file_treated_as_no_prior_access(self, lock_path):
        open(lock_path, "w").close()

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        assert wait == 0.0
        assert sleeps == []

    def test_clock_skew_future_timestamp_clamped_to_now(self, lock_path, caplog):
        """If the stored timestamp is ahead of the current clock (e.g. a lock
        file from before a reboot), the gate must clamp `last` to `now`
        rather than sleep for the entire skew + gap_s."""
        # Store a timestamp far in the future.
        with open(lock_path, "w") as f:
            f.write("9999999999.0\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            gap_s=5.0,
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        # After clamping last → now, wait = (now + gap) - now = gap.
        assert wait == pytest.approx(5.0)
        assert sleeps == [pytest.approx(5.0)]

    def test_default_clock_is_monotonic(self, lock_path):
        """A wall clock can be stepped forward, which would grant early."""
        before = time.monotonic()
        acquire_map_access_slot(gap_s=5.0, lock_path=lock_path)
        after = time.monotonic()
        with open(lock_path) as f:
            assert before <= float(f.read()) <= after

    def test_gap_is_between_grants_not_between_caller_observations(self, lock_path):
        """Issue #610: a caller preempted after the gate returns observes its
        grant late, so the next caller's observation looks early."""
        clock = [1000.0]

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        def acquire() -> float:
            return acquire_map_access_slot(gap_s=1.0, lock_path=lock_path, _sleep=sleep, _now=lambda: clock[0])

        acquire()
        sleep(0.23)  # first caller is preempted before it can look at the clock
        first_seen = clock[0]
        wait = acquire()

        assert wait == pytest.approx(0.77)
        assert clock[0] == pytest.approx(1001.0)  # second grant: a full gap after the first
        assert clock[0] - first_seen == pytest.approx(0.77)


class TestEnvVarConfiguration:
    def test_lock_path_env_var(self, tmp_path, monkeypatch):
        custom = str(tmp_path / "custom.lock")
        monkeypatch.setenv("GAMER_AI_SC2_MAP_LOCK_PATH", custom)
        acquire_map_access_slot(
            gap_s=5.0,
            _sleep=lambda s: None,
            _now=lambda: 1000.0,
        )
        assert os.path.exists(custom)

    def test_gap_env_var(self, lock_path, monkeypatch):
        monkeypatch.setenv("GAMER_AI_SC2_MAP_GAP_S", "2.5")
        with open(lock_path, "w") as f:
            f.write("1000.0\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1001.0,
        )
        assert wait == pytest.approx(1.5)

    def test_gap_env_var_invalid_falls_back_to_default(self, lock_path, monkeypatch, caplog):
        monkeypatch.setenv("GAMER_AI_SC2_MAP_GAP_S", "garbage")
        with open(lock_path, "w") as f:
            f.write("1000.0\n")

        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        assert wait == pytest.approx(DEFAULT_GAP_S)
        assert sleeps == [pytest.approx(DEFAULT_GAP_S)]

    def test_gap_env_var_negative_falls_back_to_default(self, lock_path, monkeypatch):
        monkeypatch.setenv("GAMER_AI_SC2_MAP_GAP_S", "-1")
        with open(lock_path, "w") as f:
            f.write("1000.0\n")

        sleeps: list[float] = []
        acquire_map_access_slot(
            lock_path=lock_path,
            _sleep=sleeps.append,
            _now=lambda: 1000.0,
        )
        # Default gap (5.0) applied, so a 5s wait occurs.
        assert sleeps == [pytest.approx(DEFAULT_GAP_S)]

    def test_gap_env_var_zero_disables_gate(self, lock_path, monkeypatch):
        monkeypatch.setenv("GAMER_AI_SC2_MAP_GAP_S", "0")
        sleeps: list[float] = []
        wait = acquire_map_access_slot(
            lock_path=lock_path,
            _sleep=sleeps.append,
        )
        assert wait == 0.0
        assert sleeps == []
        assert not os.path.exists(lock_path)


def _gate_worker(
    lock_path: str,
    gap_s: float,
    result_queue: mp.Queue,
) -> None:
    """Child-process helper for multi-process serialisation test.

    Reports ``(granted, returned)``: the clock reading the gate took as its
    grant, and the reading after it returned. The process can be preempted
    between the two, so only ``granted`` is meaningful for spacing.
    """
    from games.sc2.map_access_gate import acquire_map_access_slot

    readings: list[float] = []

    def now() -> float:
        readings.append(time.monotonic())
        return readings[-1]

    acquire_map_access_slot(gap_s=gap_s, lock_path=lock_path, _now=now)
    result_queue.put((readings[-1], time.monotonic()))


@pytest.mark.skipif(
    not hasattr(__import__("os"), "fork"),
    reason="requires POSIX fork (fcntl.flock-based serialisation)",
)
class TestMultiProcess:
    def test_concurrent_workers_are_serialised_with_gap(self, lock_path):
        """Three concurrent processes hit the gate at the same time: each
        must be granted ≥ gap_s after the one before it."""
        gap = 1.0  # short for test runtime
        ctx = mp.get_context("fork")
        q: mp.Queue = ctx.Queue()

        # Seed lock file with a recent timestamp so the FIRST gate call
        # also has to wait — otherwise the test is sensitive to scheduling.
        seeded = time.monotonic()
        with open(lock_path, "w") as f:
            f.write(f"{seeded}\n")

        procs = [ctx.Process(target=_gate_worker, args=(lock_path, gap, q)) for _ in range(3)]
        for p in procs:
            p.start()
        try:
            for p in procs:
                p.join(timeout=15)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=2)
                    pytest.fail(f"gate worker pid={p.pid} did not finish within 15s")
                assert p.exitcode == 0
        finally:
            # Defensive: ensure no stragglers leak into the rest of the test session.
            for p in procs:
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2)

        results = [q.get(timeout=2) for _ in range(3)]
        slack = 0.01  # float and timer granularity only; preemption cannot shorten either check

        grants = sorted(granted for granted, _ in results)
        for earlier, later in zip([seeded, *grants], grants):
            assert later - earlier >= gap - slack, f"grants spaced {later - earlier:.3f}s apart, expected ≥ {gap}s"

        # The gate must not let anyone out before their slot. A preempted
        # worker only returns later, so this lower bound cannot flake.
        for slot, returned in enumerate(sorted(returned for _, returned in results), start=1):
            assert returned - seeded >= slot * gap - slack, f"caller {slot} returned before its slot"


class TestRealSleepIntegration:
    """One end-to-end test against the real clock to confirm the
    test-seam wiring matches actual behaviour."""

    def test_actual_clock_waits_remaining_gap(self, lock_path):
        with open(lock_path, "w") as f:
            f.write(f"{time.monotonic()}\n")

        t0 = time.monotonic()
        acquire_map_access_slot(gap_s=0.3, lock_path=lock_path)
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.25  # allow a little jitter on the low side
