"""
RLClient — TMInterface client designed for reinforcement learning.

Threading model
---------------
TMInterface fires on_run_step() on its own internal thread.
The RL training loop runs on the main (or another) thread.
They communicate through:

  _action          : the RL thread writes, the game thread reads (lock-protected)
                     shape (3,) float32 — [steer ∈ [-1,1], accel ∈ {0,1}, brake ∈ {0,1}]
  _state_queue     : the game thread writes one StepState per tick;
                     the RL thread blocks on get() to receive it.
  _respawn_event   : RL thread sets → game thread calls iface.give_up()
  _episode_ready   : game thread sets → RL thread unblocks from reset()

Because the game runs at high speed (e.g. 10×) and the policy evaluation
takes some time, multiple game ticks may pass before the RL thread reads a
state. _state_queue has maxsize=1 with a drain-before-put strategy so the
RL thread always gets the *latest* state (no stale backlog).

Finish handling
---------------
A lap is finished when the game says so: on_checkpoint_count_changed reports the
last checkpoint (the finish line), and the next on_run_step state carries the
finish and the game's own time for it (issue #599).  Track progress alone does
not end a lap while that report can still come: on some tracks (A02) 0.98 of the
centre line lies before the finish line, and a restart there would lose the
report and pay a lap that never finished.  The one fallback is for a car that
has passed the end of the centre line and had no report _REPORT_WAIT_MS of race
time later: that counts as a finish, timed where it passed the end, and is
logged as a warning.

on_checkpoint_count_changed also calls iface.prevent_simulation_finish() when the
car hits the final checkpoint. This keeps the game in run mode so on_run_step
keeps firing past the finish line and iface.give_up() continues to work.
Without this, TMInterface would enter replay-validation ("simulation") mode
where give_up() is a documented no-op.

With auto_respawn_on_finish the game thread does not restart the race until the
RL thread has read the finish state.  The first state of the new race would
otherwise replace it in _state_queue and the finish would be lost (issue #577).

Restart handling
----------------
give_up() can take effect some ticks after the call, so the next ticks may still
show the old race.  No new episode starts until the race clock is back below its
value on the give_up() tick (issue #587), or equal to it when that value is zero
or negative: a new race cannot show a positive value again that soon, so an equal
positive clock is the old race standing still (issue #594).  If neither shows,
the client calls give_up() again after _RESTART_WAIT_TICKS ticks; it never starts
an episode on a clock that has not gone back.  If no restart ever shows,
wait_episode_ready() raises.

While it waits the client holds no throttle or steering, and brakes only until the
car stops: brake held on a standing car makes it reverse (issue #600).
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
from tminterface.interface import TMInterface

from games.tmnf.best_lap import LapCapture
from games.tmnf.clients.base import PhaseAwareClient
from games.tmnf.constants import N_ACTIONS, STEER_SCALE
from games.tmnf.recording import TICK_MS, RaceRecorder
from games.tmnf.state import StateData
from games.tmnf.steering import angle_diff
from games.tmnf.track import Centerline

logger = logging.getLogger(__name__)

VELOCITY_ZERO_THRESHOLD = 0.5  # m/s — wait for car to stop before starting episode

# Default action: coast straight — no steer, no accel, no brake.
_DEFAULT_ACTION = np.array([0.0, 0.0, 0.0], dtype=np.float32)

# Hard-limit lateral offset before the client itself declares the episode done.
# This is a safety net — the env's crash_threshold_m (default 10 m) triggers first.
_HARD_CRASH_THRESHOLD_M = 50.0

# Fallback for when the game has not reported the finish.  track_progress at or
# above this means the car has passed the end of the centre line (the projection
# caps progress at the last point); just under 1.0 for rounding.
_CENTRELINE_END = 0.999
# Race time the game then has to report the finish.  On the shipped tracks the
# line comes before the end of the centre line, so the report is normally there
# first; this covers a centre line that stops a little short of the line.
_REPORT_WAIT_MS = 2000

# The finish checkpoint's time is taken only if it is this close to the race
# clock of the last tick; otherwise (e.g. -1) it is not the time of this finish.
_FINISH_TIME_TOLERANCE_MS = 100

# Wall-clock limits on waiting for a new episode. The first wait of a session is
# long because TMInterface connects in the menus: on Windows the user may still be
# loading a track. After that a respawn takes a few seconds, so reaching the limit
# means the game has frozen, was left paused, or is gone.
FIRST_EPISODE_TIMEOUT_S = 600.0
EPISODE_READY_TIMEOUT_S = 120.0

# Game ticks (10 ms of race time each) to wait for the race clock to go back
# before calling give_up() again.  On headless TMNF (issue #598) the old race ran
# on for up to 500 ticks after give_up(), and up to 979 after "press delete"
# (not used here).  1500 is 3x and 1.5x those: 15 s of race time, so 15 s of wall
# time at 1x speed, well inside EPISODE_READY_TIMEOUT_S.  The clock also never
# goes back if give_up() was called on the first tick of a race and the new race
# is first seen a tick later; the second give_up() covers that.
_RESTART_WAIT_TICKS = 1500


# ---------------------------------------------------------------------------
# Discrete action table
# Index → (accelerate, brake, steer_percent, description)
# accelerate and brake are in [0, 1]; values ≥ 0.5 are treated as True in-game.
# steer_percent is in [-100, 100]; converted to [-STEER_SCALE, STEER_SCALE] when applied.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ActionDef:
    """Definition of a single discrete action in the TMNF action table."""

    accel: float
    brake: float
    steer_percent: int
    description: str


ACTIONS: list[ActionDef] = [
    # --- full brake (accel=0, brake=1) ---
    ActionDef(0.0, 1.0, -100, "full brake + full left"),  #  0
    ActionDef(0.0, 1.0, -50, "full brake + half left"),  #  1
    ActionDef(0.0, 1.0, 0, "full brake + straight"),  #  2
    ActionDef(0.0, 1.0, 50, "full brake + half right"),  #  3
    ActionDef(0.0, 1.0, 100, "full brake + full right"),  #  4
    # --- half brake (accel=0, brake=0.5) ---
    ActionDef(0.0, 0.5, -100, "half brake + full left"),  #  5
    ActionDef(0.0, 0.5, -50, "half brake + half left"),  #  6
    ActionDef(0.0, 0.5, 0, "half brake + straight"),  #  7
    ActionDef(0.0, 0.5, 50, "half brake + half right"),  #  8
    ActionDef(0.0, 0.5, 100, "half brake + full right"),  #  9
    # --- coast (accel=0, brake=0) ---
    ActionDef(0.0, 0.0, -100, "coast + full left"),  # 10
    ActionDef(0.0, 0.0, -50, "coast + half left"),  # 11
    ActionDef(0.0, 0.0, 0, "coast + straight"),  # 12
    ActionDef(0.0, 0.0, 50, "coast + half right"),  # 13
    ActionDef(0.0, 0.0, 100, "coast + full right"),  # 14
    # --- half accel (accel=0.5, brake=0) ---
    ActionDef(0.5, 0.0, -100, "half accel + full left"),  # 15
    ActionDef(0.5, 0.0, -50, "half accel + half left"),  # 16
    ActionDef(0.5, 0.0, 0, "half accel + straight"),  # 17
    ActionDef(0.5, 0.0, 50, "half accel + half right"),  # 18
    ActionDef(0.5, 0.0, 100, "half accel + full right"),  # 19
    # --- full accel (accel=1, brake=0) ---
    ActionDef(1.0, 0.0, -100, "full accel + full left"),  # 20
    ActionDef(1.0, 0.0, -50, "full accel + half left"),  # 21
    ActionDef(1.0, 0.0, 0, "full accel + straight"),  # 22
    ActionDef(1.0, 0.0, 50, "full accel + half right"),  # 23
    ActionDef(1.0, 0.0, 100, "full accel + full right"),  # 24
]
assert len(ACTIONS) == N_ACTIONS, (
    f"ACTIONS has {len(ACTIONS)} entries but N_ACTIONS={N_ACTIONS}; update games/tmnf/constants.py to match."
)


def game_inputs(action: np.ndarray) -> tuple[bool, bool, int]:
    """``(accelerate, brake, steer)`` that *action* ``[steer, accel, brake]`` is sent to the game as."""
    return (
        bool(float(action[1]) >= 0.5),
        bool(float(action[2]) >= 0.5),
        int(float(np.clip(action[0], -1.0, 1.0)) * STEER_SCALE),
    )


def get_action_description(idx: int) -> str:
    return ACTIONS[idx].description


@dataclass
class StepState:
    """Everything the env needs to compute observations and rewards."""

    state_data: StateData
    yaw_error: float  # track heading minus car heading, [-π, π]; positive = car points right of the track
    done: bool  # True if game client detected a hard termination condition
    finished: bool = False  # True when car crossed the finish line
    ticks_this_step: int = 1  # game ticks covered by this RL step (≥1; >1 when events were skipped)
    race_time_ms: int = 0  # in-game race clock of this state
    race_id: int = 0  # RaceRecorder race this state belongs to (0 when not recording)
    # The lap's time: the game's, or on the fallback the tick the car passed the
    # end of the centre line.  None unless finished.
    finish_time_ms: int | None = None
    # (accelerate, brake, steer) the game is driven with from this state on; None if unknown.
    inputs: tuple[bool, bool, int] | None = None


class RLClient(PhaseAwareClient):
    """TMInterface client used by TMNFEnv during RL training."""

    def __init__(
        self,
        centerline_file: str,
        speed: float = 10.0,
        auto_respawn_on_finish: bool = False,
        action_window_ticks: int = 1,
        decision_offset_pct: float = 0.75,
        lookahead_steps: list[int] | None = None,
        recorder: RaceRecorder | None = None,
        capture_laps: bool = False,
    ) -> None:
        super().__init__()
        # Every tick of the lap in progress, and the last one finished until the
        # RL thread takes it (issue #723); off unless capture_laps.
        self._capture_laps = capture_laps
        self._lap: LapCapture | None = None
        self._finished_lap: LapCapture | None = None
        # Input capture for ghost replays (issue #561); None = off.
        self.recorder = recorder
        self.speed = speed
        self.centerline = Centerline(centerline_file)
        self._auto_respawn_on_finish = auto_respawn_on_finish
        self._action_window_ticks = max(1, int(action_window_ticks))
        # Configurable lookahead schedule (issue #493); None = LOOKAHEAD_STEPS default.
        self._lookahead_steps = lookahead_steps

        # --- Action windowing (issue #65) ---------------------------------
        # The window has two phases:
        #   * Observation phase (tick 0 .. _decision_idx-1): game thread emits
        #     a StepState every tick; RL thread iteratively refines the pending
        #     action.
        #   * Transit phase (tick _decision_idx .. window-1): no StepStates,
        #     pending action is locked.
        # At every window boundary the pending action is committed to the game
        # via iface.set_input_state(...).
        # When action_window_ticks == 1, _decision_idx == 0 and every tick
        # commits and emits — preserving legacy behavior bit-for-bit.
        assert action_window_ticks >= 1, "action_window_ticks must be >= 1"
        assert 0.0 < decision_offset_pct <= 1.0, "decision_offset_pct must be in (0, 1]"
        self._action_window_ticks: int = action_window_ticks
        if action_window_ticks > 1:
            # Clamp to [1, window-1] so there's at least one observation tick
            # and at least one transit tick.
            self._decision_idx: int = max(
                1,
                min(action_window_ticks - 1, int(action_window_ticks * decision_offset_pct)),
            )
        else:
            self._decision_idx = 0
        self._window_tick: int = 0
        self._force_commit_next_tick: bool = True
        # Game thread only: the inputs last sent to the game.
        self._inputs: tuple[bool, bool, int] = (False, False, 0)
        # Game ticks suppressed during the transit phase, pending attribution
        # to the next emitted StepState so cumulative tick totals are preserved.
        self._pending_transit_ticks: int = 0

        # Shared state — written by RL thread, read by game thread.
        # _pending_action is what the RL thread is iteratively refining;
        # _committed_action is what the game is currently being driven with.
        # shape (3,): [steer ∈ [-1,1], accel ∈ {0,1}, brake ∈ {0,1}]
        self._pending_action: np.ndarray = _DEFAULT_ACTION.copy()
        self._committed_action: np.ndarray = _DEFAULT_ACTION.copy()
        self._action_lock = threading.Lock()

        # Shared state — written by game thread, read by RL thread
        self._state_queue: queue.Queue[StepState] = queue.Queue(maxsize=1)
        self._respawn_event = threading.Event()
        self._episode_ready = threading.Event()
        self._had_episode = False  # selects the wait limit in wait_episode_ready
        # Makes request_respawn() and the game thread's "episode ready" atomic.
        self._ready_lock = threading.Lock()
        # Game thread only.  Race time on the last give_up() tick while the
        # restart has not shown yet (else None), and the ticks waited for it.
        self._restart_clock_ms: int | None = None
        self._restart_wait_ticks: int = 0
        # Game thread only.  Braking of the car during that wait.
        self._wait_brake_released = False
        self._wait_min_speed = math.inf

        self._running = False  # False = braking to a stop, True = episode running
        self._registered_event = threading.Event()
        self._stop_event = threading.Event()

        # Set by game thread when a lap completes (auto-respawn path only).
        # The game thread acts on it on the first later tick where the finish
        # step has been read out of _state_queue.
        self._finish_respawn_pending: bool = False
        # Game thread only.  Finish time the game reported for the current race;
        # None until it does, cleared on every restart.
        self._game_finish_ms: int | None = None
        # Game thread only, both cleared like _game_finish_ms.  Race time at which
        # the car passed the end of the centre line, and whether the finish of
        # this race has been logged.
        self._passed_end_ms: int | None = None
        self._finish_logged = False

        # Backwards-compatibility flag retained for older tests/code that
        # still expect this internal attribute to exist.
        self._simulation_finish_delivered: bool = False
        # Debug: tick counter for periodic logging
        self._tick: int = 0
        # Tracks ticks elapsed within the current action window.
        # A state is emitted to the RL thread only when this reaches
        # _action_window_ticks, then it resets to 0.
        self._window_tick: int = 0
        # Cached nearest centerline index from the previous tick.  Passed as
        # hint_idx to project_with_forward() so it only searches a local window
        # (O(window)) instead of the full centerline (O(N)) every tick.
        # Reset to None on respawn so the first tick does a full scan.
        self._last_centerline_idx: int | None = None
        self._last_race_time_ms: int = 0

    # ------------------------------------------------------------------
    # RL-thread API
    # ------------------------------------------------------------------

    def take_finished_lap(self) -> LapCapture | None:
        """The last finished lap's samples, once."""
        lap, self._finished_lap = self._finished_lap, None
        return lap

    def wait_registered(self, timeout: float = 15.0) -> bool:
        """Block until on_registered fires (or timeout). Returns True on success."""
        return self._registered_event.wait(timeout=timeout)

    def stop(self) -> None:
        """Unblock any waiting RL-thread calls so the process can exit cleanly."""
        self._stop_event.set()
        self._episode_ready.set()  # unblock wait_episode_ready

    def set_action(self, action: np.ndarray) -> None:
        """Set the next pending action. Thread-safe.

        Stored in _pending_action; copied to _committed_action and applied to
        the game at the next window boundary (or immediately when
        action_window_ticks == 1).

        action: shape (3,) float32 — [steer ∈ [-1,1], accel ∈ {0,1}, brake ∈ {0,1}]
        accel and brake are thresholded at 0.5 when applied to the game.
        """
        with self._action_lock:
            self._pending_action = action

    def get_step_state(self, timeout: float | None = None) -> StepState | None:
        """Block until the game thread delivers the next state.

        Returns None if *timeout* wall-clock seconds pass without one.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._stop_event.is_set():
            wait = 1.0 if deadline is None else max(0.0, min(1.0, deadline - time.monotonic()))
            try:
                return self._state_queue.get(timeout=wait)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    return None
        raise RuntimeError("RLClient stopped while waiting for step state")

    def request_respawn(self) -> None:
        """Signal the game thread to respawn the car. Call before wait_episode_ready()."""
        logger.debug(
            "[RLClient] request_respawn: setting _respawn_event (running=%s finish_pending=%s queue_size=%d)",
            self._running,
            self._finish_respawn_pending,
            self._state_queue.qsize(),
        )
        with self._ready_lock:
            self._episode_ready.clear()
            self._respawn_event.set()

    def wait_episode_ready(self, timeout: float | None = None) -> StepState:
        """
        Block until the car has stopped after respawn (BRAKING_START → RUNNING).
        Returns the first state of the new episode.

        Raises RuntimeError if none arrives within *timeout* wall-clock seconds,
        so that an unattended run fails instead of waiting for ever. The default
        is FIRST_EPISODE_TIMEOUT_S until one episode has started, then
        EPISODE_READY_TIMEOUT_S.
        """
        if timeout is None:
            timeout = EPISODE_READY_TIMEOUT_S if self._had_episode else FIRST_EPISODE_TIMEOUT_S
        if not self._had_episode:
            logger.info("Waiting up to %g s for a race to start. Load a track in TMNF if none is loaded.", timeout)
        logger.debug(
            "[RLClient] wait_episode_ready: blocking (running=%s finish_pending=%s queue_size=%d)",
            self._running,
            self._finish_respawn_pending,
            self._state_queue.qsize(),
        )
        wait_count = 0
        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            if self._episode_ready.wait(timeout=max(0.0, min(1.0, deadline - time.monotonic()))):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"no new episode from the game after {timeout:g} s: TMNF is frozen or gone")
            wait_count += 1
            logger.warning(
                "[RLClient] wait_episode_ready: still waiting after %ds "
                "(running=%s finish_pending=%s respawn_set=%s queue_size=%d)",
                wait_count,
                self._running,
                self._finish_respawn_pending,
                self._respawn_event.is_set(),
                self._state_queue.qsize(),
            )
        if self._stop_event.is_set():
            raise RuntimeError("RLClient stopped while waiting for episode ready")
        logger.debug("[RLClient] wait_episode_ready: _episode_ready fired — reading first state")
        self._episode_ready.clear()
        state = self._state_queue.get(timeout=30.0)
        self._had_episode = True
        return state

    # ------------------------------------------------------------------
    # TMInterface callbacks — called by the game thread
    # ------------------------------------------------------------------

    def on_registered(self, iface: TMInterface) -> None:
        logger.info("Connected. RLClient running at %sx speed.", self.speed)
        iface.execute_command(f"set speed {self.speed}")
        self._registered_event.set()

    def on_run_step(self, iface: TMInterface, _time: int) -> None:
        self._tick += 1

        # Handle a pending respawn request from the RL thread.
        if self._respawn_event.is_set():
            self._respawn_event.clear()
            logger.debug(
                "[RLClient] on_run_step t=%d: _respawn_event set → give_up() (running=%s finish_pending=%s)",
                _time,
                self._running,
                self._finish_respawn_pending,
            )
            self._give_up(iface, _time)
            self._running = False
            self._window_tick = 0
            self._force_commit_next_tick = True
            self._pending_transit_ticks = 0
            # A lap respawn still pending belongs to the episode being dropped.
            self._finish_respawn_pending = False
            self._lap = self._finished_lap = None
            if self.recorder is not None:
                self.recorder.new_episode()
            return

        # Pending auto-respawn after a finished lap.  Nothing is emitted while it
        # is pending, so a non-empty queue means the finish state is still
        # unread: hold the restart back, or the new race's first state would
        # replace it.  Returning here also keeps these ticks out of the recording.
        if self._running and self._finish_respawn_pending:
            if not self._state_queue.empty():
                return
            logger.debug("[RLClient] on_run_step t=%d: _finish_respawn_pending → give_up()", _time)
            self._finish_respawn_pending = False
            self._episode_ready.clear()
            self._give_up(iface, _time)  # restart race from position zero
            self._running = False
            self._window_tick = 0
            self._force_commit_next_tick = True
            self._pending_transit_ticks = 0
            self._lap = None
            if self.recorder is not None:
                self.recorder.new_race()
            return

        # give_up() can take effect some ticks after the call, when the hint has
        # already been set again from the old position: search the whole track
        # when the race clock shows that the car has been moved to the start.
        if _time < self._last_race_time_ms:
            self._last_centerline_idx = None
            self._forget_finish()
        self._last_race_time_ms = _time

        state = iface.get_simulation_state()
        data = StateData(
            state,
            centerline=self.centerline,
            hint_idx=self._last_centerline_idx,
            lookahead_steps=self._lookahead_steps,
        )
        self._last_centerline_idx = data._centerline_idx
        speed_ms = data.velocity.magnitude()
        if self.recorder is not None:
            self.recorder.record_tick(_time, data)
        if self._running and self._lap is not None:
            # Before this tick's commit: self._inputs is what is in effect now.
            p = data.position
            self._lap.add(_time, p.x, p.y, p.z, speed_ms, self._inputs, STEER_SCALE)

        if self._tick % 100 == 0:
            logger.debug(
                "[RLClient] tick=%d t=%d running=%s speed=%.2fm/s progress=%s",
                self._tick,
                _time,
                self._running,
                speed_ms,
                data.track_progress,
            )

        # Extra logging as car approaches finish.
        if data.track_progress is not None and data.track_progress >= 0.85:
            logger.debug(
                "[RLClient] on_run_step t=%d: approaching finish progress=%.4f (running=%s finish_pending=%s)",
                _time,
                data.track_progress,
                self._running,
                self._finish_respawn_pending,
            )

        if not self._running:
            restarted = self._restart_has_shown(iface, _time)
            # Always the whole state, so no input left over from before the
            # restart stays applied (or is missing from the recording).
            brake = self._brake_while_waiting(speed_ms)
            iface.set_input_state(accelerate=False, brake=brake, steer=0)
            self._inputs = (False, brake, 0)
            if self.recorder is not None:
                self.recorder.record_input(_time + TICK_MS, False, brake, 0)
            if restarted and speed_ms < VELOCITY_ZERO_THRESHOLD:
                logger.debug("[RLClient] on_run_step t=%d: BRAKING_START → RUNNING (episode ready)", _time)
                self._running = True
                if self._capture_laps:
                    self._lap = LapCapture()
                    p = data.position
                    self._lap.add(_time, p.x, p.y, p.z, speed_ms, self._inputs, STEER_SCALE)
                self._window_tick = 0
                self._force_commit_next_tick = True
                self._pending_transit_ticks = 0
                step_state = StepState(
                    state_data=data,
                    yaw_error=self._compute_yaw_error(data),
                    done=False,
                    race_time_ms=_time,
                    race_id=self.recorder.race_id if self.recorder is not None else 0,
                    inputs=self._inputs,
                )
                with self._ready_lock:
                    # A respawn requested during this tick makes the state stale.
                    if not self._respawn_event.is_set():
                        self._drain_and_put(step_state)
                        self._episode_ready.set()
        else:
            finish_time_ms = self._finish_time_ms(_time, data.track_progress)
            finished = finish_time_ms is not None
            hard_crash = data.lateral_offset is not None and abs(data.lateral_offset) > _HARD_CRASH_THRESHOLD_M

            # Action windowing (issue #65):
            #   Observation phase (tick 0 .. _decision_idx-1): emit StepState
            #   Transit phase (tick _decision_idx .. window-1): suppress emit
            # Commit (set_input_state) fires only at window tick 0.
            # When action_window_ticks == 1, every tick commits and emits.
            window_tick = self._window_tick
            episode_ending = finished or hard_crash

            if finished:
                if self.recorder is not None:
                    self.recorder.mark_finish(finish_time_ms)
                if self._lap is not None:
                    # Only a lap the game reported can be the best lap.
                    if self._game_finish_ms is not None:
                        self._lap.finish_time_ms = finish_time_ms
                        self._finished_lap = self._lap
                    self._lap = None
                if not self._finish_logged:
                    self._finish_logged = True
                    self._log_finish(_time, finish_time_ms, data.track_progress)

            is_window_start = (self._action_window_ticks == 1) or (window_tick == 0)
            in_observation_phase = (self._action_window_ticks == 1) or (window_tick < self._decision_idx)

            # --- Commit boundary: apply pending action to the game.
            if is_window_start or self._force_commit_next_tick or episode_ending:
                with self._action_lock:
                    self._committed_action = self._pending_action.copy()
                accel, brake, steer = self._inputs = game_inputs(self._committed_action)
                iface.set_input_state(accelerate=accel, brake=brake, steer=steer)
                if self.recorder is not None:
                    # set_input_state takes effect on the next physics tick.
                    self.recorder.record_input(_time + TICK_MS, accel, brake, steer)
                self._force_commit_next_tick = False

            if finished and self._auto_respawn_on_finish:
                self._finish_respawn_pending = True
                done = False
                logger.info("[RLClient] on_run_step t=%d: auto-respawn pending set", _time)
            else:
                done = finished or hard_crash

            # --- StepState gating: emit during observation phase only.
            # Always emit on termination so the env sees the final state.
            if in_observation_phase or episode_ending:
                ticks_this_step = 1 + self._pending_transit_ticks
                self._pending_transit_ticks = 0
                step_state = StepState(
                    state_data=data,
                    yaw_error=self._compute_yaw_error(data),
                    done=done,
                    finished=finished,
                    ticks_this_step=ticks_this_step,
                    race_time_ms=_time,
                    race_id=self.recorder.race_id if self.recorder is not None else 0,
                    finish_time_ms=finish_time_ms,
                    inputs=self._inputs,
                )
                self._drain_and_put(step_state)
            else:
                # Transit phase: suppress StepState, accumulate tick count.
                self._pending_transit_ticks += 1

            # --- Advance window pointer.
            self._window_tick = (window_tick + 1) % self._action_window_ticks

    def on_checkpoint_count_changed(self, iface: TMInterface, current: int, target: int) -> None:
        logger.info(
            "[RLClient] on_checkpoint_count_changed %d/%d (running=%s finish_pending=%s)",
            current,
            target,
            self._running,
            self._finish_respawn_pending,
        )
        if current >= target:
            # A report outside a running race belongs to a race being dropped.
            # The time is read first: prevent_simulation_finish() overwrites it.
            if self._running and not self._finish_respawn_pending and self._game_finish_ms is None:
                self._game_finish_ms = self._read_finish_time(iface)
            # Prevent TMInterface from entering replay-validation ("simulation") mode
            # when the finish line is crossed. Without this, give_up() becomes a no-op
            # (documented TMInterface limitation) and the race never resets.
            iface.prevent_simulation_finish()

    def on_laps_count_changed(self, iface: TMInterface, current: int) -> None:
        logger.info(
            "[RLClient] on_laps_count_changed laps=%d (running=%s finish_pending=%s respawn_set=%s)",
            current,
            self._running,
            self._finish_respawn_pending,
            self._respawn_event.is_set(),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _finish_time_ms(self, race_time_ms: int, progress: float | None) -> int | None:
        """The time of the lap that has just finished, or None while it has not.

        The game's report decides.  Without one, a car that passed the end of the
        centre line _REPORT_WAIT_MS ago has finished, at the time it passed it.
        """
        if self._game_finish_ms is not None:
            return min(self._game_finish_ms, race_time_ms)
        if self._passed_end_ms is None and progress is not None and progress >= _CENTRELINE_END:
            self._passed_end_ms = race_time_ms
        if self._passed_end_ms is not None and race_time_ms - self._passed_end_ms >= _REPORT_WAIT_MS:
            return self._passed_end_ms
        return None

    def _log_finish(self, race_time_ms: int, finish_time_ms: int, progress: float | None) -> None:
        by_game = self._game_finish_ms is not None
        logger.log(
            logging.INFO if by_game else logging.WARNING,
            "[RLClient] on_run_step t=%d: FINISH DETECTED by %s, time=%d ms progress=%s "
            "(auto_respawn=%s queue_size=%d)",
            race_time_ms,
            "game" if by_game else f"fallback (no report {_REPORT_WAIT_MS} ms after the end of the centre line)",
            finish_time_ms,
            progress,
            self._auto_respawn_on_finish,
            self._state_queue.qsize(),
        )

    def _forget_finish(self) -> None:
        """Drop what is known about the finish of the race that is ending."""
        self._game_finish_ms = None
        self._passed_end_ms = None
        self._finish_logged = False

    def _read_finish_time(self, iface: TMInterface) -> int:
        """The game's time for the finish just reported, in race milliseconds.

        Taken from the finish checkpoint.  Should that be unreadable, the race
        clock of the tick that crossed the line (the one after the last
        on_run_step) stands in, which is within one tick of it.
        """
        tick_time_ms = self._last_race_time_ms + TICK_MS
        try:
            time_ms = int(iface.get_simulation_state().cp_data.cp_times[-1].time)
        except Exception:
            logger.warning("[RLClient] could not read the finish time; using t=%d", tick_time_ms, exc_info=True)
            return tick_time_ms
        if abs(time_ms - self._last_race_time_ms) > _FINISH_TIME_TOLERANCE_MS:
            logger.warning("[RLClient] implausible finish time %d ms; using t=%d", time_ms, tick_time_ms)
            return tick_time_ms
        return time_ms

    def _give_up(self, iface: TMInterface, race_time_ms: int) -> None:
        """Restart the race and start watching for the restart to show."""
        self._forget_finish()
        # Also on this tick: the throttle must not stay held while give_up() is pending.
        iface.set_input_state(accelerate=False, brake=True, steer=0)
        iface.give_up()
        self._wait_brake_released = False
        self._wait_min_speed = math.inf
        self._last_centerline_idx = None  # full scan on next tick after respawn
        self._restart_clock_ms = race_time_ms
        self._restart_wait_ticks = 0

    def _restart_has_shown(self, iface: TMInterface, race_time_ms: int) -> bool:
        """False while the states may still belong to the race before give_up()."""
        if self._restart_clock_ms is None:
            return True
        self._restart_wait_ticks += 1
        # A positive race time cannot repeat within this wait: equal means unchanged.
        if race_time_ms > self._restart_clock_ms or race_time_ms == self._restart_clock_ms > 0:
            if self._restart_wait_ticks >= _RESTART_WAIT_TICKS:
                logger.warning(
                    "[RLClient] race clock did not go back within %d ticks of give_up() (t=%d, give_up at t=%d); "
                    "calling give_up() again",
                    _RESTART_WAIT_TICKS,
                    race_time_ms,
                    self._restart_clock_ms,
                )
                self._give_up(iface, race_time_ms)
            return False
        self._restart_clock_ms = None
        return True

    def _brake_while_waiting(self, speed_ms: float) -> bool:
        """Brake until the car stops, then let go: a held brake reverses it.

        A speed that rises under braking means it is already reversing (or
        falling), so the brake is released then too.
        """
        if speed_ms < VELOCITY_ZERO_THRESHOLD or speed_ms > self._wait_min_speed + VELOCITY_ZERO_THRESHOLD:
            self._wait_brake_released = True
        self._wait_min_speed = min(self._wait_min_speed, speed_ms)
        return not self._wait_brake_released

    def _drain_and_put(self, step_state: StepState) -> None:
        """Replace any unread state in the queue with the newest one.

        If the RL thread hadn't yet read the previous state, carry its tick
        count forward so the new state's ticks_this_step reflects every game
        tick that fired since the last successful read.
        """
        try:
            evicted = self._state_queue.get_nowait()
            step_state.ticks_this_step += evicted.ticks_this_step
        except queue.Empty:
            pass
        if step_state.done or step_state.finished or self._tick % 100 == 0:
            logger.debug(
                "[RLClient] _drain_and_put: finished=%s done=%s progress=%s",
                step_state.finished,
                step_state.done,
                step_state.state_data.track_progress,
            )
        self._state_queue.put(step_state)

    def _compute_yaw_error(self, data: StateData) -> float:
        """Signed heading error: track yaw minus car yaw, wrapped to [-π, π]."""
        assert data.track_forward is not None  # always set when centerline is provided
        track_fwd = data.track_forward
        track_yaw = math.atan2(float(track_fwd[0]), float(track_fwd[2]))
        return angle_diff(track_yaw, data.rotation.yaw())
