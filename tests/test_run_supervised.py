"""Tests for scripts/run_supervised.py (issue #489).  No network, no VM."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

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
    assert len(calls) == 3 and sleeps == [7, 7]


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

    assert rs.deallocate_azure_vm(http=http) is True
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

    assert rs.deallocate_azure_vm(http=http) is False


def test_main_completion_alerts_marks_and_deallocates(tmp_path, monkeypatch):
    exp = tmp_path / "exp"
    exp.mkdir()
    (exp / "training_params.yaml").write_text("x: 1\n")
    monkeypatch.setattr(rs, "_experiment_dir", lambda e, g: exp)
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: (True, 0, 2))
    alerts, dealloc = [], []
    monkeypatch.setattr(rs, "send_alert", lambda m, **k: alerts.append(m))
    monkeypatch.setattr(rs, "deallocate_azure_vm", lambda: dealloc.append(1))
    assert rs.main(["e", "--deallocate-azure-vm"]) == 0
    assert "COMPLETED" in alerts[0] and dealloc == [1]
    assert (exp / rs.MARKER_NAME).exists()

    # Second start: marker present -> no work, no alert, no deallocate.
    alerts.clear()
    dealloc.clear()
    assert rs.main(["e", "--deallocate-azure-vm"]) == 0
    assert alerts == [] and dealloc == []


def test_main_failure_alerts_and_returns_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "_experiment_dir", lambda e, g: None)
    monkeypatch.setattr(rs, "supervise", lambda *a, **k: (False, 7, 3))
    alerts = []
    monkeypatch.setattr(rs, "send_alert", lambda m, **k: alerts.append(m))
    monkeypatch.setattr(rs, "deallocate_azure_vm", lambda: None)
    assert rs.main(["e"]) == 7
    assert "FAILED" in alerts[0]
