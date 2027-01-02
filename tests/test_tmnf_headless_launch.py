"""Headless launch: the TMInterface connect wait and the map loader (issue #752).

A fake game stands in for TMInterface, on a fake clock: nothing here sleeps or
needs tminterface.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

for _name in ("tminterface", "tminterface.client", "tminterface.interface", "tminterface.structs"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
if not hasattr(sys.modules["tminterface.client"], "Client"):
    sys.modules["tminterface.client"].Client = type("Client", (), {})
if not hasattr(sys.modules["tminterface.interface"], "TMInterface"):
    sys.modules["tminterface.interface"].TMInterface = MagicMock

from games.tmnf.clients import connect as connect_module
from games.tmnf.tools import headless_load_map as loader


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.listeners: list = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        for listener in self.listeners:
            listener()


class _FakeThread:
    """The library's message thread: records whether it was told to stop before the join."""

    def __init__(self, iface: _FakeIface) -> None:
        self.iface = iface

    def join(self, timeout: float | None = None) -> None:
        self.iface.events.append("joined running" if self.iface.running else "joined stopped")


class _FakeIface:
    def __init__(self, game: _FakeGame) -> None:
        self.game = game
        self.registered = False
        self.closed = False
        self.client = None
        self.thread = _FakeThread(self)
        self.running = True
        self.events: list[str] = []
        self.closed_at: float | None = None
        self.mfile = MagicMock()

    def register(self, client) -> None:
        self.client = client
        self.game.register(self)

    def close(self) -> None:
        self.events.append("deregister")
        self.closed = True
        self.closed_at = self.game.clock.now

    def get_checkpoint_state(self):
        if self.game.loaded_at is None or self.game.clock.now < self.game.loaded_at:
            raise RuntimeError("no player info")
        return object()

    def execute_command(self, command: str) -> None:
        if command.startswith("map "):
            self.game.map_command()


class _FakeGame:
    """Menus until *menu_at*; a map command then loads it in *load_s*, and the
    intro lasts *intro_s* (None: until Return, which ``press_return`` is)."""

    def __init__(self, clock: _Clock, menu_at=0.0, load_s=5.0, intro_s: float | None = 20.0) -> None:
        self.clock, self.menu_at, self.load_s, self.intro_s = clock, menu_at, load_s, intro_s
        self.loaded_at: float | None = None
        self.race_at: float | None = None
        self.clock_runs = True
        self.accepts = lambda number: "yes"  # "yes", "refuse" or "silent"
        self.map_commands: list[float] = []
        self.ifaces: list[_FakeIface] = []
        clock.listeners.append(self.tick)

    def register(self, iface: _FakeIface) -> None:
        self.ifaces.append(iface)
        answer = self.accepts(len(self.ifaces))
        if answer == "silent":
            return
        iface.registered = True
        if answer == "yes":
            iface.client.on_registered(iface)

    def map_command(self) -> None:
        self.map_commands.append(self.clock.now)
        if self.clock.now < self.menu_at:
            return  # ignored while the menus load
        # A command on a loading or loaded map starts the load over.
        self.loaded_at = self.clock.now + self.load_s
        self.race_at = None if self.intro_s is None else self.loaded_at + self.intro_s

    def press_return(self) -> None:
        if self.loaded_at is not None and self.clock.now >= self.loaded_at:
            self.race_at = min(self.race_at or self.clock.now, self.clock.now)

    def tick(self) -> None:
        if self.race_at is None or self.clock.now < self.race_at or not self.ifaces:
            return
        iface = self.ifaces[-1]
        if iface.registered and not iface.closed and hasattr(iface.client, "on_run_step"):
            elapsed = self.clock.now - self.race_at if self.clock_runs else 0.0
            iface.client.on_run_step(iface, int(-2600 + 1000 * elapsed))


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(connect_module, "time", clock)
    monkeypatch.setattr(loader, "time", clock)

    class _Event:
        """threading.Event whose wait passes on the fake clock."""

        def __init__(self) -> None:
            self.flag = False

        def set(self) -> None:
            self.flag = True

        def wait(self, timeout: float) -> bool:
            if not self.flag:
                clock.sleep(timeout)
            return self.flag

    monkeypatch.setattr(loader, "threading", types.SimpleNamespace(Event=_Event))
    return clock


#: The thread is stopped and joined, and only then is the client deregistered.
_RELEASED = ["joined stopped", "deregister"]


# ---------------------------------------------------------------------------
# connect()
# ---------------------------------------------------------------------------


def _connect(game: _FakeGame, timeout_s: float):
    client = types.SimpleNamespace(done=False)
    client.on_registered = lambda iface: setattr(client, "done", True)

    def wait_registered(seconds: float) -> bool:
        if not client.done:
            game.clock.sleep(seconds)
        return client.done

    return connect_module.connect(client, wait_registered, lambda: _FakeIface(game), timeout_s)


def test_connect_at_the_first_attempt(clock):
    game = _FakeGame(clock)
    assert _connect(game, 120) is game.ifaces[0]
    assert len(game.ifaces) == 1


def test_connect_waits_longer_than_15_seconds_for_an_answer(clock):
    game = _FakeGame(clock)

    def answer_late():
        iface = game.ifaces[-1]
        if clock.now >= 25 and not iface.registered:
            iface.registered = True
            iface.client.on_registered(iface)

    game.accepts = lambda number: "silent"
    clock.listeners.append(answer_late)
    assert _connect(game, 120) is game.ifaces[-1]
    assert 25 <= clock.now < 30


@pytest.mark.parametrize("problem", ["silent", "refuse"])
def test_connect_tries_again_and_logs_each_failure(clock, problem, caplog):
    game = _FakeGame(clock)
    game.accepts = lambda number: problem if number < 3 else "yes"
    assert _connect(game, 120) is game.ifaces[2]
    assert [iface.closed for iface in game.ifaces] == [True, True, False]
    assert [iface.events for iface in game.ifaces] == [_RELEASED, _RELEASED, []]
    assert "attempt 2 failed" in caplog.text
    # The thread of an unanswered attempt is let out of the library's wait.
    assert (game.ifaces[0].mfile.read(4) == (0xFF01).to_bytes(4, "little")) == (problem == "silent")


@pytest.mark.parametrize("problem", ["silent", "refuse"])
def test_connect_gives_up_within_the_timeout(clock, problem):
    game = _FakeGame(clock)
    game.accepts = lambda number: problem
    with pytest.raises(RuntimeError, match="did not connect within 90 s"):
        _connect(game, 90)
    assert 90 <= clock.now < 92
    assert all(iface.closed for iface in game.ifaces)


def test_connect_timeout_from_the_environment(monkeypatch):
    monkeypatch.delenv("TMNF_CONNECT_TIMEOUT_S", raising=False)
    assert connect_module.connect_timeout_s() == connect_module.CONNECT_TIMEOUT_S
    monkeypatch.setenv("TMNF_CONNECT_TIMEOUT_S", "42.5")
    assert connect_module.connect_timeout_s() == 42.5
    for bad in ("0", "-1", "nan", "inf"):
        monkeypatch.setenv("TMNF_CONNECT_TIMEOUT_S", bad)
        with pytest.raises(ValueError, match="TMNF_CONNECT_TIMEOUT_S"):
            connect_module.connect_timeout_s()


# ---------------------------------------------------------------------------
# load_map()
# ---------------------------------------------------------------------------


def _load(monkeypatch, game: _FakeGame, timeout_s: float = 180, server: bool = True, flag=None):
    monkeypatch.setattr(loader, "TMInterface", lambda _name: _FakeIface(game))
    monkeypatch.setattr(loader, "_server_exists", lambda: server)
    return loader.load_map("A03-Race", "false", timeout_s, None if flag is None else str(flag))


def test_a_long_intro_is_not_restarted_by_another_map_command(monkeypatch, clock):
    # Before #752 the command was sent every 30 s, so this intro never ended.
    game = _FakeGame(clock, menu_at=20, intro_s=60)
    assert _load(monkeypatch, game) is None
    assert [t >= game.menu_at for t in game.map_commands] == [False, True]
    assert clock.now < game.map_commands[-1] + 5 + 60 + 3 + loader._RELEASE_S


def test_the_loader_releases_every_client_and_gives_the_game_time_to_drop_the_last(monkeypatch, clock):
    game = _FakeGame(clock)
    assert _load(monkeypatch, game) is None
    assert [iface.events for iface in game.ifaces] == [_RELEASED] * len(game.ifaces)
    assert loader._RELEASE_S >= 2  # the game drops a silent client after 2 s
    assert clock.now - game.ifaces[-1].closed_at >= loader._RELEASE_S


def test_intro_flag_lets_the_shell_end_the_intro(monkeypatch, clock, tmp_path):
    game = _FakeGame(clock, intro_s=None)  # waits for Return
    flag = tmp_path / "intro"
    flag.touch()  # left over from an earlier attempt
    pressed_without_map: list[float] = []

    def shell():
        if flag.exists():
            if game.loaded_at is None:
                pressed_without_map.append(clock.now)
            game.press_return()

    clock.listeners.append(shell)
    assert _load(monkeypatch, game, flag=flag) is None
    assert not pressed_without_map
    assert not flag.exists()


def test_a_slow_load_is_restarted_less_and_less_often(monkeypatch, clock):
    game = _FakeGame(clock, load_s=45, intro_s=1)  # longer than the first resend
    assert _load(monkeypatch, game) is None
    assert len(game.map_commands) == 2


@pytest.mark.parametrize(
    ("stage", "game_kwargs", "server"),
    [
        ("server", {}, False),
        ("menu", {"menu_at": 10_000}, True),
        ("intro", {"intro_s": None}, True),
    ],
)
def test_failure_names_the_stage(monkeypatch, clock, tmp_path, stage, game_kwargs, server):
    game = _FakeGame(clock, **game_kwargs)
    flag = tmp_path / "intro"
    assert _load(monkeypatch, game, server=server, flag=flag) == stage
    assert 180 <= clock.now < 190
    assert not flag.exists()
    assert all(iface.closed for iface in game.ifaces)


def test_failure_when_the_game_takes_no_client(monkeypatch, clock):
    game = _FakeGame(clock)
    game.accepts = lambda number: "silent"
    assert _load(monkeypatch, game) == "connect"
    assert 180 <= clock.now < 190


def test_a_race_whose_clock_stands_still_is_not_running(monkeypatch, clock):
    game = _FakeGame(clock, intro_s=1)
    game.clock_runs = False
    assert _load(monkeypatch, game) == "countdown"
    assert 180 <= clock.now < 190


def test_main_reports_the_stage_and_fails(monkeypatch, clock, caplog):
    monkeypatch.setattr(loader, "_server_exists", lambda: False)
    monkeypatch.setattr(sys, "argv", ["headless_load_map", "A03-Race", "--timeout", "5"])
    assert loader.main() == 1
    assert "failed at stage 'server'" in caplog.text
