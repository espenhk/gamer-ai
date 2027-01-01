"""Tests for scripts/run_supervised.py (issue #489).  No network, no VM."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "run_supervised", Path(__file__).resolve().parent.parent / "scripts" / "run_supervised.py"
)
rs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rs)


def _runner(codes):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, codes[len(calls) - 1])

    return run, calls


def test_supervise_restarts_until_clean_exit():
    run, calls = _runner([1, 3, 0])
    sleeps = []
    ok, code, restarts = rs.supervise(["x"], run=run, sleep=sleeps.append, restart_delay_s=7)
    assert (ok, code, restarts) == (True, 0, 2)
    assert len(calls) == 3 and sleeps == [7, 14]


def test_supervise_gives_up_after_max_restarts():
    run, calls = _runner([1, 1, 1, 1])
    ok, code, restarts = rs.supervise(["x"], max_restarts=1, run=run, sleep=lambda s: None)
    assert (ok, code, restarts) == (False, 1, 1)
    assert len(calls) == 2  # initial run + exactly one restart


def test_send_alert_writes_log_and_posts_json(tmp_path, monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        seen["url"], seen["body"] = req.full_url, req.data
        return Resp()

    monkeypatch.setattr(rs.urllib.request, "urlopen", fake_urlopen)
    log = tmp_path / "a.log"
    rs.send_alert("done", webhook_url="http://hook", log_path=log)
    assert "done" in log.read_text()
    assert json.loads(seen["body"]) == {"text": "done", "content": "done"}
    rs.send_alert("plain", webhook_url="http://hook", alert_format="plain")
    assert seen["body"] == b"plain"


def test_send_alert_never_raises(tmp_path, monkeypatch):
    def boom(req, timeout):
        raise OSError("down")

    monkeypatch.setattr(rs.urllib.request, "urlopen", boom)
    rs.send_alert("x", webhook_url="http://hook", log_path=tmp_path / "l.log")


def test_deallocate_calls_arm_with_imds_identity():
    calls = []

    def http(url, method="GET", headers=None, timeout_s=15.0):
        calls.append((method, url, headers))
        if "instance/compute" in url:
            return {"subscriptionId": "sub", "resourceGroupName": "rg", "name": "vm0"}
        if "oauth2/token" in url:
            return {"access_token": "tok"}
        return {}

    assert rs.deallocate_azure_vm(http=http) == (True, None)
    method, url, headers = calls[-1]
    assert method == "POST"
    assert url.startswith(
        "https://management.azure.com/subscriptions/sub/resourceGroups/rg"
        "/providers/Microsoft.Compute/virtualMachines/vm0/deallocate"
    )
    assert headers["Authorization"] == "Bearer tok"


def test_deallocate_outside_azure_returns_false():
    def http(*a, **k):
        raise OSError("no IMDS")

    ok, err = rs.deallocate_azure_vm(http=http)
    assert ok is False and "no IMDS" in err


def test_supervise_gives_up_on_consecutive_fast_failures():
    run, calls = _runner([1] * 10)
    t = iter(range(0, 1000, 1))  # each attempt "runs" 1 s: always fast
    sleeps = []
    ok, code, restarts = rs.supervise(
        ["x"],
        max_fast_failures=3,
        fast_failure_s=60,
        restart_delay_s=10,
        run=run,
        sleep=sleeps.append,
        clock=lambda: next(t),
    )
    assert (ok, code) == (False, 1)
    assert len(calls) == 3
    assert sleeps == [10, 20]  # exponential backoff


def test_supervise_long_runs_reset_fast_failure_counter():
    run, calls = _runner([1, 1, 1, 1, 1, 0])
    # attempts last 1000 s each (clock jumps) -> never "fast"
    ticks = iter(range(0, 100000, 500))
    ok, code, restarts = rs.supervise(
        ["x"],
        max_fast_failures=2,
        fast_failure_s=60,
        run=run,
        sleep=lambda s: None,
        clock=lambda: next(ticks),
    )
    assert ok is True and len(calls) == 6


def test_send_alert_sets_user_agent_and_does_not_log_url(monkeypatch, caplog):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        return Resp()

    monkeypatch.setattr(rs.urllib.request, "urlopen", fake)
    rs.send_alert("m", webhook_url="https://x/secret")
    assert seen["ua"].startswith("gamer-ai")
    rs.send_alert("m", webhook_url="no-scheme-SECRETTOKEN")  # real ValueError
    assert "SECRETTOKEN" not in caplog.text


def _stub_dir(monkeypatch, d):
    monkeypatch.setattr(rs, "resolve_experiment_dir", lambda **k: d)


def test_main_completion_alerts_marks_and_deallocates(tmp_path, monkeypatch):
    _stub_dir(monkeypatch, tmp_path / "exp")
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: (True, 0, 2))
    alerts, dealloc = [], []
    monkeypatch.setattr(rs, "send_alert", lambda m, **k: alerts.append(m))
    monkeypatch.setattr(rs, "deallocate_azure_vm", lambda: dealloc.append(1) or (True, None))
    assert rs.main(["e", "--deallocate-azure-vm"]) == 0
    assert len(alerts) == 1 and "COMPLETED" in alerts[0] and dealloc == [1]
    assert (tmp_path / "exp" / rs.MARKER_NAME).exists()

    # Second start: marker present -> no work, no alert, no deallocate.
    alerts.clear()
    dealloc.clear()
    assert rs.main(["e", "--deallocate-azure-vm"]) == 0
    assert alerts == [] and dealloc == []


def test_main_failed_deallocate_sends_second_alert(tmp_path, monkeypatch):
    _stub_dir(monkeypatch, tmp_path / "exp")
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: (True, 0, 0))
    alerts = []
    monkeypatch.setattr(rs, "send_alert", lambda m, **k: alerts.append(m))
    monkeypatch.setattr(rs, "deallocate_azure_vm", lambda: (False, "HTTPError: 403"))
    rs.main(["e", "--deallocate-azure-vm"])
    assert len(alerts) == 2
    assert "FAILED" in alerts[1] and "STILL RUNNING" in alerts[1] and "403" in alerts[1]


def test_main_failure_alerts_and_returns_exit_code(tmp_path, monkeypatch):
    _stub_dir(monkeypatch, tmp_path / "exp")
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: (False, 7, 3))
    alerts, dealloc = [], []
    monkeypatch.setattr(rs, "send_alert", lambda m, **k: alerts.append(m))
    monkeypatch.setattr(rs, "deallocate_azure_vm", lambda: dealloc.append(1) or (True, None))
    assert rs.main(["e", "--deallocate-azure-vm"]) == 7
    assert "FAILED" in alerts[0] and dealloc == [1]
    assert not (tmp_path / "exp" / rs.MARKER_NAME).exists()


def test_main_requires_exactly_one_target():
    with pytest.raises(SystemExit):
        rs.main([])
    with pytest.raises(SystemExit):
        rs.main(["e", "--grid-config", "x.yaml"])


def test_grid_mode_runs_grid_search_with_track(tmp_path, monkeypatch):
    _stub_dir(monkeypatch, tmp_path / "exp")
    seen = {}

    def fake_supervise(cmd, **k):
        seen["cmd"] = cmd
        return True, 0, 0

    monkeypatch.setattr(rs, "supervise", fake_supervise)
    monkeypatch.setattr(rs, "send_alert", lambda *a, **k: None)
    rs.main(["--grid-config", "g.yaml", "--track", "t1"])
    assert seen["cmd"][1:3] == ["grid_search.py", "g.yaml"] and seen["cmd"][-2:] == ["--track", "t1"]


# --- experiment-directory resolution: the real adapter, no mocks ---------------


def test_resolved_dirs_match_what_each_entry_point_computes():
    """The SAC grid run lands under .../sac/..., main.py under the master's policy."""
    cfg = Path(__file__).resolve().parent.parent / "games/tmnf/config/gs_sac_long_horizon.yaml"
    grid_dir = rs.resolve_experiment_dir(game="tmnf", grid_config=cfg)
    main_dir = rs.resolve_experiment_dir(game="tmnf", experiment="gs_sac_long_horizon")
    assert grid_dir.parts[-4:] == ("tmnf", "sac", "a03_centerline", "gs_sac_long_horizon")
    assert grid_dir != main_dir  # why the docs must use --grid-config
    assert "sac" not in main_dir.parts  # master policy_type is not sac
    other = rs.resolve_experiment_dir(game="tmnf", grid_config=cfg, track="other_track")
    assert other.parts[-2] == "other_track"


def test_grid_with_a_one_value_list_is_refused(tmp_path):
    """grid_search would train in a sub-folder that the harness does not look at."""
    cfg = tmp_path / "g.yaml"
    text = "base_name: x\ngame: car_racing\ntraining_params:\n  n_sims: 1\n  population_size: {}\n"
    cfg.write_text(text.format("[4]"))
    with pytest.raises(SystemExit, match="plain values.*population_size"):
        rs.resolve_experiment_dir(game="car_racing", grid_config=cfg)
    cfg.write_text(text.format("4"))
    assert rs.resolve_experiment_dir(game="car_racing", grid_config=cfg).name == "x"
    cfg.write_text("base_name: x\ngame: sc2\ntraining_params:\n  map_name: [MoveToBeacon]\n")
    assert rs.resolve_experiment_dir(game="sc2", grid_config=cfg).name == "x"


def test_refusal_says_where_a_list_valued_setting_goes(tmp_path):
    """A top-level hidden_sizes list is a sweep; the message points at policy_params (#673)."""
    cfg = tmp_path / "g.yaml"
    text = "base_name: x\ngame: sc2\ntraining_params:\n  policy_type: sc2_reinforce\n  {}\n"
    for line in ("hidden_sizes: [[16, 16]]", "hidden_sizes: [16, 32, 16]"):
        cfg.write_text(text.format(line))
        with pytest.raises(SystemExit, match=r"hidden_sizes.*training_params\.policy_params"):
            rs.resolve_experiment_dir(game="sc2", grid_config=cfg)
    cfg.write_text(text.format("policy_params: {hidden_sizes: [16, 32, 16]}"))
    assert rs.resolve_experiment_dir(game="sc2", grid_config=cfg).name == "x"
    template = rs.REPO_ROOT / "games/sc2/config/gs_reinforce_template.yaml"
    assert rs.resolve_experiment_dir(game="sc2", grid_config=template).name == "v2"


def test_grid_with_top_level_spatial_layers_is_accepted(tmp_path):
    """screen_layers / minimap_layers cannot go under policy_params; a flat list is a value (#673)."""
    cfg = tmp_path / "g.yaml"
    cfg.write_text(
        "base_name: x\ngame: sc2\ntraining_params:\n  policy_type: sc2_cnn\n"
        "  screen_layers: [player_relative, selected]\n  minimap_layers: []\n"
    )
    assert rs.resolve_experiment_dir(game="sc2", grid_config=cfg).name == "x"


def test_same_named_dirs_do_not_collide_marker_follows_resolved_dir(tmp_path, monkeypatch):
    """Two same-named dirs exist; only the resolved one's marker matters."""
    sac, gen = tmp_path / "sac" / "e", tmp_path / "genetic" / "e"
    for d in (sac, gen):
        d.mkdir(parents=True)
        (d / "training_params.yaml").write_text("x: 1\n")
    (gen / rs.MARKER_NAME).write_text("old\n")  # stale marker in the other dir
    _stub_dir(monkeypatch, sac)
    ran = []
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: ran.append(1) or (True, 0, 0))
    monkeypatch.setattr(rs, "send_alert", lambda *a, **k: None)
    rs.main(["e"])
    assert ran and (sac / rs.MARKER_NAME).exists()
    ran.clear()
    rs.main(["e"])  # "reboot": resolved dir has marker now -> no run
    assert ran == []


def test_stall_watcher_alerts_once_and_rearms(tmp_path):
    import os

    ck = tmp_path / "sac_sb3_checkpoint.zip"
    ck.write_text("x")
    os.utime(ck, (1000, 1000))
    now = [1000.0]
    alerts = []
    w = rs.StallWatcher(tmp_path, 600, alerts.append, now=lambda: now[0])
    w._started = 0.0
    assert w.check() is False  # fresh checkpoint
    now[0] = 1700.0
    assert w.check() is True and "STALL" in alerts[0]
    assert w.check() is False  # same stall: no repeat
    os.utime(ck, (1800, 1800))  # progress resumes
    now[0] = 1900.0
    assert w.check() is False
    now[0] = 2500.0
    assert w.check() is True and len(alerts) == 2


def test_stall_watcher_without_any_file_counts_from_start(tmp_path):
    now = [0.0]
    alerts = []
    w = rs.StallWatcher(tmp_path, 100, alerts.append, now=lambda: now[0])
    w._started = 0.0
    now[0] = 50.0
    assert w.check() is False
    now[0] = 150.0
    assert w.check() is True
