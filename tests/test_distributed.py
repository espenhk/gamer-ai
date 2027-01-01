"""
Tests for distributed grid search — coordinator re-queue logic and JSON round-trip.

These tests do NOT require a live TMInterface session; they use synthetic data.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
import urllib.request

import pytest

from distributed.coordinator import Coordinator
from distributed.protocol import (
    ComboSpec,
    ResultPayload,
    combo_from_dict,
    combo_to_dict,
    experiment_from_dict,
    experiment_to_json,
    result_from_dict,
    result_to_dict,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_combo(name: str = "test_combo") -> ComboSpec:
    return ComboSpec(
        name=name,
        track="a03_centerline",
        training_params={"speed": 10.0, "n_sims": 5, "mutation_scale": 0.05, "in_game_episode_s": 30.0},
        reward_params={"progress_weight": 10000.0},
    )


def _make_experiment_data_dict(name: str = "test_combo") -> dict:
    """Return a minimal ExperimentData-compatible dict for round-trip tests."""
    from framework.analytics import (
        ExperimentData,
        GreedySimResult,
        RunTrace,
    )

    data = ExperimentData(
        experiment_name=name,
        probe_results=[],
        cold_start_restarts=[],
        greedy_sims=[
            GreedySimResult(
                sim=1,
                reward=123.4,
                improved=True,
                throttle_counts=[5, 10, 85],
                total_steps=100,
                trace=RunTrace(pos_x=[0.0, 1.0], pos_z=[0.0, 2.0], throttle_state=[(0, 1)], total_reward=123.4),
            ),
            GreedySimResult(
                sim=2,
                reward=100.0,
                improved=False,
                throttle_counts=[10, 10, 80],
                total_steps=100,
            ),
        ],
        probe_floor=None,
        weights_file="experiments/a03_centerline/test_combo/policy_weights.yaml",
        reward_config_file="experiments/a03_centerline/test_combo/reward_config.yaml",
        training_params={"speed": 10.0, "n_sims": 5},
        timings={"greedy_s": 42.0},
        track="a03_centerline",
    )
    return data


# ---------------------------------------------------------------------------
# Protocol serialisation
# ---------------------------------------------------------------------------


class TestComboSpecSerialization:
    def test_round_trip(self):
        spec = _make_combo()
        d = combo_to_dict(spec)
        recovered = combo_from_dict(d)
        assert recovered.name == spec.name
        assert recovered.track == spec.track
        assert recovered.training_params == spec.training_params
        assert recovered.reward_params == spec.reward_params

    def test_dict_is_json_serialisable(self):
        spec = _make_combo()
        json.dumps(combo_to_dict(spec))  # must not raise


class TestResultPayloadSerialization:
    def test_round_trip(self):
        payload = ResultPayload(name="x", data_json='{"experiment_name": "x"}')
        d = result_to_dict(payload)
        recovered = result_from_dict(d)
        assert recovered.name == payload.name
        assert recovered.data_json == payload.data_json


class TestExperimentDataSerialization:
    def test_to_json_produces_valid_json(self):
        data = _make_experiment_data_dict()
        json_str = experiment_to_json(data)
        parsed = json.loads(json_str)
        assert parsed["experiment_name"] == "test_combo"

    def test_round_trip_greedy_sims(self):
        original = _make_experiment_data_dict()
        json_str = experiment_to_json(original)
        recovered = experiment_from_dict(json.loads(json_str))

        assert len(recovered.greedy_sims) == 2
        assert recovered.greedy_sims[0].reward == pytest.approx(123.4)
        assert recovered.greedy_sims[0].improved is True
        assert recovered.greedy_sims[1].improved is False

    def test_round_trip_preserves_throttle_counts(self):
        original = _make_experiment_data_dict()
        recovered = experiment_from_dict(json.loads(experiment_to_json(original)))
        assert recovered.greedy_sims[0].throttle_counts == [5, 10, 85]

    def test_round_trip_preserves_trace(self):
        original = _make_experiment_data_dict()
        recovered = experiment_from_dict(json.loads(experiment_to_json(original)))
        trace = recovered.greedy_sims[0].trace
        assert trace is not None
        assert trace.pos_x == [0.0, 1.0]
        assert trace.total_reward == pytest.approx(123.4)

    def test_round_trip_none_trace(self):
        original = _make_experiment_data_dict()
        recovered = experiment_from_dict(json.loads(experiment_to_json(original)))
        assert recovered.greedy_sims[1].trace is None

    def test_round_trip_metadata(self):
        original = _make_experiment_data_dict()
        recovered = experiment_from_dict(json.loads(experiment_to_json(original)))
        assert recovered.training_params == {"speed": 10.0, "n_sims": 5}
        assert recovered.timings["greedy_s"] == pytest.approx(42.0)
        assert recovered.track == "a03_centerline"

    def test_round_trip_task_metric_fields(self):
        """finish_time_s, mean_abs_lateral_offset, reward_components survive round-trip."""
        from framework.analytics import ExperimentData, GreedySimResult

        comps = {"progress": 8.5, "step_penalty": -0.1, "finish_bonus": 100.0}
        data = ExperimentData(
            experiment_name="task_metric_test",
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=[
                GreedySimResult(
                    sim=1,
                    reward=99.0,
                    improved=True,
                    throttle_counts=[0, 0, 100],
                    total_steps=50,
                    finish_time_s=42.5,
                    mean_abs_lateral_offset=1.23,
                    reward_components=comps,
                ),
                GreedySimResult(
                    sim=2,
                    reward=10.0,
                    improved=False,
                    throttle_counts=[0, 50, 50],
                    total_steps=50,
                    # None fields: ensure they round-trip as None
                ),
            ],
            probe_floor=None,
            weights_file="",
            reward_config_file="",
            training_params={},
            timings={},
        )
        recovered = experiment_from_dict(json.loads(experiment_to_json(data)))
        s0 = recovered.greedy_sims[0]
        assert s0.finish_time_s == pytest.approx(42.5)
        assert s0.mean_abs_lateral_offset == pytest.approx(1.23)
        assert s0.reward_components == comps
        s1 = recovered.greedy_sims[1]
        assert s1.finish_time_s is None
        assert s1.mean_abs_lateral_offset is None
        assert s1.reward_components is None

    def test_round_trip_sc2_analytics_fields(self):
        """action_counts, obs_averages, xy_hist, skipped_frames survive round-trip.

        JSON serialises int dict keys as strings; the loader must restore them
        to int so callers continue to index by fn_idx integer.
        """
        from framework.analytics import ExperimentData, GreedySimResult

        hist = [[i + j for j in range(8)] for i in range(8)]
        data = ExperimentData(
            experiment_name="sc2_fields_test",
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=[
                GreedySimResult(
                    sim=1,
                    reward=5.0,
                    improved=True,
                    throttle_counts=[0, 0, 0],
                    total_steps=50,
                    game_extras={
                        "action_counts": {0: 10, 1: 5, 2: 85},
                        "obs_averages": {"army_count": 3.0, "minerals": 150.0},
                        "xy_hist": hist,
                        "skipped_frames": 12,
                    },
                ),
                GreedySimResult(
                    sim=2,
                    reward=3.0,
                    improved=False,
                    throttle_counts=[0, 0, 0],
                    total_steps=50,
                ),
            ],
            probe_floor=None,
            weights_file="",
            reward_config_file="",
            training_params={},
            timings={},
        )
        recovered = experiment_from_dict(json.loads(experiment_to_json(data)))
        s0 = recovered.greedy_sims[0]
        # action_counts keys must come back as int, not str.
        assert s0.extra("action_counts") == {0: 10, 1: 5, 2: 85}
        assert all(isinstance(k, int) for k in s0.extra("action_counts"))
        assert s0.extra("obs_averages") == {"army_count": 3.0, "minerals": 150.0}
        assert s0.extra("xy_hist") == hist
        assert s0.extra("skipped_frames") == 12
        s1 = recovered.greedy_sims[1]
        assert s1.game_extras is None

    def test_legacy_top_level_sc2_fields_load_into_game_extras(self):
        """experiment_data.json written before #444 (top-level SC2 fields) still loads."""
        from framework.analytics import ExperimentData, GreedySimResult

        data = ExperimentData(
            experiment_name="legacy",
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=[GreedySimResult(sim=1, reward=1.0, improved=True, throttle_counts=[0, 0, 0], total_steps=5)],
            probe_floor=None,
            weights_file="",
            reward_config_file="",
            training_params={},
            timings={},
        )
        d = json.loads(experiment_to_json(data))
        sim = d["greedy_sims"][0]
        sim.pop("game_extras")
        sim.update(
            action_counts={"0": 4, "2": 6},
            obs_averages={"minerals": 50.0},
            supply_capped_fraction=0.25,
            build_order=[[1.0, "SCV"]],
        )
        s0 = experiment_from_dict(d).greedy_sims[0]
        assert s0.extra("action_counts") == {0: 4, 2: 6}
        assert s0.extra("obs_averages") == {"minerals": 50.0}
        assert s0.extra("supply_capped_fraction") == 0.25
        assert s0.extra("build_order") == [[1.0, "SCV"]]
        assert s0.extra("xy_hist") is None
        assert "action_counts" not in vars(s0)

    def test_numpy_arrays_serialised(self):
        """Numpy arrays in RunTrace should be serialised to lists without error."""
        try:
            import numpy as np
        except ImportError:
            pytest.skip("numpy not available")

        from framework.analytics import ExperimentData, GreedySimResult, RunTrace

        data = ExperimentData(
            experiment_name="np_test",
            probe_results=[],
            cold_start_restarts=[],
            greedy_sims=[
                GreedySimResult(
                    sim=1,
                    reward=1.0,
                    improved=True,
                    throttle_counts=[0, 0, 100],
                    total_steps=100,
                    trace=RunTrace(
                        pos_x=np.array([1.0, 2.0, 3.0]),
                        pos_z=np.array([4.0, 5.0, 6.0]),
                        throttle_state=[],
                        total_reward=1.0,
                    ),
                )
            ],
            probe_floor=None,
            weights_file="",
            reward_config_file="",
            training_params={},
            timings={},
        )
        json_str = experiment_to_json(data)
        recovered = experiment_from_dict(json.loads(json_str))
        assert recovered.greedy_sims[0].trace.pos_x == [1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# Coordinator — work queue and re-queue logic
# ---------------------------------------------------------------------------

_TEST_TOKEN = "test-secret"


def _wait_until(pred, timeout: float = 10.0) -> None:
    """Poll ``pred`` instead of sleeping a fixed time (slow CI safe)."""
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.02)


class TestCoordinator:
    def _start_coord(self, combos, hb_timeout=30.0):
        """Start a coordinator on an OS-assigned free port (port=0)."""
        coord = Coordinator(combos, token=_TEST_TOKEN, port=0, heartbeat_timeout=hb_timeout)
        coord.start()
        time.sleep(0.05)  # give the server thread a moment to accept connections
        return coord

    def _url(self, coord, path: str) -> str:
        return f"http://localhost:{coord.port}{path}"

    def _auth_headers(self, extra: dict | None = None) -> dict:
        h = {"Authorization": f"Bearer {_TEST_TOKEN}"}
        if extra:
            h.update(extra)
        return h

    def _get(self, coord, path: str):
        import urllib.request

        req = urllib.request.Request(self._url(coord, path), headers=self._auth_headers())
        return urllib.request.urlopen(req, timeout=5)

    def _post(self, coord, path: str, body: bytes):
        import urllib.request

        req = urllib.request.Request(
            self._url(coord, path),
            data=body,
            method="POST",
            headers=self._auth_headers(
                {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                }
            ),
        )
        return urllib.request.urlopen(req, timeout=5)

    def _monitor_opener(self):
        import http.cookiejar
        import urllib.request

        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        return opener

    def test_work_queue_serves_all_combos(self):
        combos = [_make_combo(f"c{i}") for i in range(3)]
        coord = self._start_coord(combos)

        names_received = []
        for _ in range(3):
            with self._get(coord, "/work") as r:
                assert r.status == 200
                spec = combo_from_dict(json.loads(r.read()))
                names_received.append(spec.name)

        # Fourth request should be 204 (queue empty, items in-progress, hb_timeout=30 s)
        with self._get(coord, "/work") as r:
            assert r.status == 204

        coord.stop()
        assert set(names_received) == {"c0", "c1", "c2"}

    def test_status_endpoint(self):
        combos = [_make_combo("s1"), _make_combo("s2")]
        coord = self._start_coord(combos)

        with self._get(coord, "/status") as r:
            status = json.loads(r.read())

        assert status["total"] == 2
        assert status["queued"] == 2
        assert status["done"] == 0
        assert "runs" not in status
        coord.stop()

    def test_monitor_login_page_served_without_bearer_token(self):
        import urllib.request

        coord = self._start_coord([_make_combo("monitor_test")])
        with urllib.request.urlopen(self._url(coord, "/monitor"), timeout=5) as r:
            body = r.read().decode()

        assert r.status == 200
        assert "Run monitor login" in body
        coord.stop()

    def test_monitor_login_does_not_leak_custom_username(self):
        import urllib.request

        coord = Coordinator(
            [_make_combo("monitor_test")],
            token=_TEST_TOKEN,
            port=0,
            heartbeat_timeout=30.0,
            monitor_username="private-user",
        )
        coord.start()
        time.sleep(0.05)

        with urllib.request.urlopen(self._url(coord, "/monitor"), timeout=5) as r:
            body = r.read().decode()

        assert r.status == 200
        assert 'value=""' in body
        assert "private-user" not in body
        coord.stop()

    def test_monitor_api_requires_login(self):
        import urllib.error
        import urllib.request

        coord = self._start_coord([_make_combo("monitor_test")])
        req = urllib.request.Request(self._url(coord, "/monitor/api/status"))
        try:
            urllib.request.urlopen(req, timeout=5)
            assert False, "expected 401"
        except urllib.error.HTTPError as e:
            assert e.code == 401

        coord.stop()

    def test_monitor_login_rejects_invalid_credentials(self):
        import urllib.error
        import urllib.request

        coord = self._start_coord([_make_combo("monitor_test")])
        body = urllib.parse.urlencode({"username": "monitor", "password": "wrong"}).encode()
        req = urllib.request.Request(
            self._url(coord, "/monitor/login"),
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(body)),
            },
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            assert False, "expected 401"
        except urllib.error.HTTPError as e:
            assert e.code == 401
            assert "Invalid username or password." in e.read().decode()

        coord.stop()

    def test_monitor_api_reports_run_states_after_login(self):
        import urllib.request

        combos = [_make_combo("queued_run"), _make_combo("active_run")]
        coord = self._start_coord(combos)
        opener = self._monitor_opener()
        body = urllib.parse.urlencode({"username": "monitor", "password": _TEST_TOKEN}).encode()
        login_req = urllib.request.Request(
            self._url(coord, "/monitor/login"),
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Content-Length": str(len(body)),
            },
        )
        with opener.open(login_req, timeout=5) as r:
            assert r.geturl().endswith("/monitor")
            html = r.read().decode()
            assert '""": "&quot;"' not in html

        work_req = urllib.request.Request(
            self._url(coord, "/work"),
            headers=self._auth_headers({"X-Worker-Id": "box-a"}),
        )
        with urllib.request.urlopen(work_req, timeout=5) as r:
            assert r.status == 200
            spec = combo_from_dict(json.loads(r.read()))
            assert spec.name == "queued_run"

        with opener.open(self._url(coord, "/monitor/api/status"), timeout=5) as r:
            status = json.loads(r.read())

        runs = {run["name"]: run for run in status["runs"]}
        assert runs["queued_run"]["state"] == "in_progress"
        assert runs["queued_run"]["worker_id"] == "box-a"
        assert runs["active_run"]["state"] == "queued"

        data = _make_experiment_data_dict("queued_run")
        payload = ResultPayload(name="queued_run", data_json=experiment_to_json(data))
        result_body = json.dumps(result_to_dict(payload)).encode()
        with self._post(coord, "/result", result_body) as r:
            assert r.status == 200

        with opener.open(self._url(coord, "/monitor/api/status"), timeout=5) as r:
            status = json.loads(r.read())

        runs = {run["name"]: run for run in status["runs"]}
        assert runs["queued_run"]["state"] == "done"
        assert runs["queued_run"]["best_reward"] == pytest.approx(123.4)
        coord.stop()

    def test_result_accepted_and_done_event_fires(self):
        combo = _make_combo("done_test")
        coord = self._start_coord([combo])

        # Fetch work
        with self._get(coord, "/work") as r:
            assert r.status == 200

        # Post result
        data = _make_experiment_data_dict("done_test")
        payload = ResultPayload(name="done_test", data_json=experiment_to_json(data))
        body = json.dumps(result_to_dict(payload)).encode()
        with self._post(coord, "/result", body) as r:
            assert r.status == 200

        assert coord._done_event.is_set()
        runs = coord.wait_for_all()
        assert len(runs) == 1
        assert runs[0][0] == "done_test"
        coord.stop()

    def test_unknown_combo_name_rejected(self):
        import urllib.error

        coord = self._start_coord([_make_combo("known")])

        data = _make_experiment_data_dict("unknown")
        payload = ResultPayload(name="unknown", data_json=experiment_to_json(data))
        body = json.dumps(result_to_dict(payload)).encode()
        try:
            self._post(coord, "/result", body)
            assert False, "expected 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400

        assert not coord._done_event.is_set()
        coord.stop()

    def test_duplicate_result_ignored(self):
        combo = _make_combo("dup_test")
        coord = self._start_coord([combo])

        with self._get(coord, "/work") as r:
            assert r.status == 200

        def _post_result():
            data = _make_experiment_data_dict("dup_test")
            payload = ResultPayload(name="dup_test", data_json=experiment_to_json(data))
            body = json.dumps(result_to_dict(payload)).encode()
            with self._post(coord, "/result", body) as r:
                return json.loads(r.read())

        resp1 = _post_result()
        assert resp1.get("status") == "ok"
        assert coord._done_event.is_set()

        resp2 = _post_result()
        assert resp2.get("ignored") == "duplicate"
        assert len(coord._results) == 1
        coord.stop()

    def test_stale_worker_item_requeued(self):
        """An item not heartbeated within heartbeat_timeout should be re-queued."""
        combo = _make_combo("requeue_test")
        # hb_timeout=0.5 → monitor fires every 0.5 s; dispatch gives a one-timeout
        # grace period, so the item becomes stale after ~2×timeout ≈ 1 s.
        coord = self._start_coord([combo], hb_timeout=0.5)

        # Fetch work (marks as in-progress) but send NO heartbeats
        with self._get(coord, "/work") as r:
            assert r.status == 200

        # Wait long enough for the monitor to re-queue the stale item
        # (needs > 2×hb_timeout to clear the initial grace period)
        time.sleep(2.5)

        # Item should now be back in the queue
        with self._get(coord, "/work") as r:
            assert r.status == 200
            spec = combo_from_dict(json.loads(r.read()))
            assert spec.name == "requeue_test"

        coord.stop()

    def test_heartbeat_prevents_requeue(self):
        """A worker sending heartbeats should NOT have its item re-queued."""
        combo = _make_combo("hb_test")
        coord = self._start_coord([combo], hb_timeout=1.0)

        with self._get(coord, "/work") as r:
            assert r.status == 200

        # Send heartbeats every 0.3 s for 1.5 s — should keep item alive
        def send_hbs():
            for _ in range(5):
                body = json.dumps({"name": "hb_test", "worker_id": "tester"}).encode()
                try:
                    self._post(coord, "/heartbeat", body)
                except Exception:
                    pass
                time.sleep(0.3)

        hb_thread = threading.Thread(target=send_hbs, daemon=True)
        hb_thread.start()
        hb_thread.join()

        # Queue should still be empty (item is still in-progress, not re-queued)
        with self._get(coord, "/work") as r:
            assert r.status == 204

        coord.stop()

    def test_empty_queue_returns_immediately(self):
        coord = self._start_coord([])
        runs = coord.wait_for_all()
        assert runs == []
        coord.stop()

    def test_unauthorized_request_rejected(self):
        """Requests with wrong or missing token must receive 401."""
        import urllib.error
        import urllib.request

        coord = self._start_coord([_make_combo("auth_test")])

        # No token
        try:
            with urllib.request.urlopen(self._url(coord, "/work"), timeout=5):
                assert False, "expected 401"
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # Wrong token
        req = urllib.request.Request(
            self._url(coord, "/work"),
            headers={"Authorization": "Bearer wrong-token"},
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            assert False, "expected 401"
        except urllib.error.HTTPError as e:
            assert e.code == 401

        coord.stop()

    def test_lan_only_allows_private_and_loopback_client_ips(self):
        coord = Coordinator([], token=_TEST_TOKEN, allow_non_lan=False)

        class _H:
            def __init__(self, ip):
                self.client_address = (ip, 12345)
                self.status = None

            def send_response(self, code):
                self.status = code

            def send_header(self, _k, _v):
                pass

            def end_headers(self):
                pass

        for ip in ("127.0.0.1", "192.168.1.25", "10.0.0.8", "169.254.1.2"):
            h = _H(ip)
            assert coord._check_client_allowed(h)
            assert h.status is None

    def test_lan_only_rejects_public_client_ips(self):
        coord = Coordinator([], token=_TEST_TOKEN, allow_non_lan=False)

        class _H:
            def __init__(self):
                self.client_address = ("8.8.8.8", 12345)
                self.status = None

            def send_response(self, code):
                self.status = code

            def send_header(self, _k, _v):
                pass

            def end_headers(self):
                pass

        h = _H()
        assert not coord._check_client_allowed(h)
        assert h.status == 403

    def test_allow_non_lan_flag_accepts_public_client_ips(self):
        coord = Coordinator([], token=_TEST_TOKEN, allow_non_lan=True)

        class _H:
            client_address = ("8.8.8.8", 12345)

            def send_response(self, _code):
                assert False, "should not reject"

            def send_header(self, _k, _v):
                assert False, "should not reject"

            def end_headers(self):
                assert False, "should not reject"

        assert coord._check_client_allowed(_H())

    def _get_with_game(self, coord, game: str):
        """GET /work with an X-Worker-Game filter header."""
        import urllib.request

        req = urllib.request.Request(
            self._url(coord, "/work"),
            headers=self._auth_headers({"X-Worker-Game": game}),
        )
        return urllib.request.urlopen(req, timeout=5)

    def test_game_filter_returns_matching_combo(self):
        """A worker with X-Worker-Game only receives work for that game."""
        tmnf_combo = ComboSpec(
            name="tmnf_job",
            track="a03",
            training_params={},
            reward_params={},
            game="tmnf",
        )
        sc2_combo = ComboSpec(
            name="sc2_job",
            track="MoveToBeacon",
            training_params={},
            reward_params={},
            game="sc2",
        )
        coord = self._start_coord([tmnf_combo, sc2_combo])

        # SC2 worker should receive the SC2 job (second in queue).
        with self._get_with_game(coord, "sc2") as r:
            assert r.status == 200
            spec = combo_from_dict(json.loads(r.read()))
            assert spec.name == "sc2_job"
            assert spec.game == "sc2"

        coord.stop()

    def test_game_filter_skips_non_matching_combos(self):
        """A worker asking for sc2 should get 204 when only tmnf jobs are queued."""
        tmnf_combo = ComboSpec(
            name="tmnf_only",
            track="a03",
            training_params={},
            reward_params={},
            game="tmnf",
        )
        coord = self._start_coord([tmnf_combo])

        with self._get_with_game(coord, "sc2") as r:
            assert r.status == 204

        # The tmnf job should still be in the queue (not consumed).
        with self._get(coord, "/status") as r:
            status = json.loads(r.read())
        assert status["queued"] == 1

        coord.stop()

    def test_game_filter_preserves_queue_order(self):
        """Non-matching items are returned to the queue in their original order."""
        combos = [
            ComboSpec(name="tmnf_1", track="a03", training_params={}, reward_params={}, game="tmnf"),
            ComboSpec(name="tmnf_2", track="a03", training_params={}, reward_params={}, game="tmnf"),
            ComboSpec(name="sc2_1", track="map", training_params={}, reward_params={}, game="sc2"),
        ]
        coord = self._start_coord(combos)

        # An SC2 worker should skip tmnf_1 and tmnf_2 and receive sc2_1.
        with self._get_with_game(coord, "sc2") as r:
            assert r.status == 200
            spec = combo_from_dict(json.loads(r.read()))
            assert spec.name == "sc2_1"

        # The two tmnf jobs must still be in the queue in original order.
        for expected in ["tmnf_1", "tmnf_2"]:
            with self._get_with_game(coord, "tmnf") as r:
                assert r.status == 200
                spec = combo_from_dict(json.loads(r.read()))
                assert spec.name == expected

        coord.stop()

    def test_skip_endpoint_returns_item_to_queue(self):
        """POST /skip puts the named in-progress item back at the front of the queue."""
        combo = ComboSpec(
            name="skip_me",
            track="a03",
            training_params={},
            reward_params={},
            game="tmnf",
        )
        coord = self._start_coord([combo])

        # Claim the work item (no game filter — generic worker).
        with self._get(coord, "/work") as r:
            assert r.status == 200

        # The item should now be in-progress.
        with self._get(coord, "/status") as r:
            status = json.loads(r.read())
        assert status["in_progress"] == 1
        assert status["queued"] == 0

        # Return the item via POST /skip.
        skip_body = json.dumps({"name": "skip_me"}).encode()
        with self._post(coord, "/skip", skip_body) as r:
            assert r.status == 200

        # The item should be back in the queue.
        with self._get(coord, "/status") as r:
            status = json.loads(r.read())
        assert status["queued"] == 1
        assert status["in_progress"] == 0

        coord.stop()

    def test_skip_unknown_item_is_no_op(self):
        """POST /skip for an item not in progress returns 200 with a note."""
        coord = self._start_coord([_make_combo("existing")])

        skip_body = json.dumps({"name": "nonexistent"}).encode()
        with self._post(coord, "/skip", skip_body) as r:
            assert r.status == 200
            resp = json.loads(r.read())
            assert "note" in resp

        coord.stop()

    # ---- failure reporting / attempt limit (issue #535) ----

    def _fail(self, coord, name: str, error: str = "boom"):
        return self._post(coord, "/fail", json.dumps({"name": name, "error": error}).encode())

    def _status(self, coord) -> dict:
        with self._get(coord, "/status") as r:
            return json.loads(r.read())

    def test_fail_requeues_until_max_attempts_then_gives_up(self):
        coord = Coordinator([_make_combo("flaky")], token=_TEST_TOKEN, port=0, max_attempts=2)
        coord.start()
        time.sleep(0.05)

        with self._get(coord, "/work"):
            pass
        with self._fail(coord, "flaky") as r:
            assert "re-queued" in json.loads(r.read())["outcome"]
        assert self._status(coord)["queued"] == 1
        assert not coord._done_event.is_set()

        with self._get(coord, "/work"):
            pass
        with self._fail(coord, "flaky", "second failure") as r:
            assert "failed after 2 attempts" in json.loads(r.read())["outcome"]

        assert coord._done_event.wait(timeout=2)
        assert coord.wait_for_all() == []
        assert coord.failed_runs() == {"flaky": "second failure"}
        status = self._status(coord)
        assert (status["done"], status["failed"], status["total"], status["queued"]) == (1, 1, 1, 0)
        coord.stop()

    def test_fail_for_item_not_in_progress_is_no_op(self):
        coord = self._start_coord([_make_combo("idle")])
        with self._fail(coord, "idle") as r:
            assert "note" in json.loads(r.read())
        assert self._status(coord)["queued"] == 1
        coord.stop()

    def test_fail_malformed_body_rejected(self):
        import urllib.error

        coord = self._start_coord([_make_combo("x")])
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            self._post(coord, "/fail", b"not json")
        assert exc_info.value.code == 400
        coord.stop()

    def test_fail_error_text_is_truncated(self):
        coord = Coordinator([_make_combo("long")], token=_TEST_TOKEN, port=0, max_attempts=1)
        coord.start()
        with self._get(coord, "/work"):
            pass
        with self._fail(coord, "long", "x" * 5000):
            pass
        assert len(coord.failed_runs()["long"]) == 500
        coord.stop()

    def test_one_failed_combo_does_not_block_the_others(self):
        combos = [_make_combo("good"), _make_combo("bad")]
        coord = Coordinator(combos, token=_TEST_TOKEN, port=0, max_attempts=1)
        coord.start()
        for _ in combos:
            with self._get(coord, "/work"):
                pass
        with self._fail(coord, "bad"):
            pass
        assert not coord._done_event.is_set()
        payload = ResultPayload(name="good", data_json=experiment_to_json(_make_experiment_data_dict("good")))
        with self._post(coord, "/result", json.dumps(result_to_dict(payload)).encode()):
            pass
        assert coord._done_event.wait(timeout=2)
        assert [name for name, _ in coord.wait_for_all()] == ["good"]
        assert list(coord.failed_runs()) == ["bad"]
        coord.stop()

    def test_monitor_api_reports_failed_state(self):
        coord = Coordinator([_make_combo("bad")], token=_TEST_TOKEN, port=0, max_attempts=1)
        coord.start()
        with self._get(coord, "/work"):
            pass
        with self._fail(coord, "bad"):
            pass
        payload = coord._build_monitor_status_payload()
        assert payload["failed"] == 1
        assert payload["runs"][0]["state"] == "failed"
        coord.stop()

    def test_stale_item_gives_up_after_max_attempts(self):
        """A combo that keeps timing out (e.g. hangs) must not re-queue forever."""
        coord = Coordinator([_make_combo("hang")], token=_TEST_TOKEN, port=0, heartbeat_timeout=0.3, max_attempts=2)
        coord.start()
        for _ in range(2):
            with self._get(coord, "/work"):
                pass
            # Wait for the monitor to drop the silent item rather than sleeping a fixed time.
            _wait_until(lambda: not coord._in_progress)
        assert coord._done_event.wait(timeout=5)
        assert "hang" in coord.failed_runs()
        coord.stop()

    def test_skip_does_not_consume_an_attempt(self):
        coord = Coordinator([_make_combo("skipped")], token=_TEST_TOKEN, port=0, max_attempts=1)
        coord.start()
        for _ in range(3):
            with self._get(coord, "/work"):
                pass
            with self._post(coord, "/skip", json.dumps({"name": "skipped"}).encode()):
                pass
        assert coord.failed_runs() == {}
        assert coord._attempts["skipped"] == 0
        coord.stop()

    def test_late_result_replaces_failure_and_clears_queued_copy(self):
        coord = Coordinator([_make_combo("late")], token=_TEST_TOKEN, port=0, max_attempts=2)
        coord.start()
        with self._get(coord, "/work"):
            pass
        with self._fail(coord, "late"):
            pass  # re-queued
        assert self._status(coord)["queued"] == 1
        payload = ResultPayload(name="late", data_json=experiment_to_json(_make_experiment_data_dict("late")))
        with self._post(coord, "/result", json.dumps(result_to_dict(payload)).encode()):
            pass
        status = self._status(coord)
        assert status["queued"] == 0  # must not be handed out again
        assert coord.failed_runs() == {}
        assert coord._done_event.is_set()
        coord.stop()

    def test_stale_fail_from_previous_owner_is_ignored(self):
        """Worker A times out, B takes over; A's late /fail must not evict B's live dispatch."""
        coord = Coordinator([_make_combo("c")], token=_TEST_TOKEN, port=0, heartbeat_timeout=0.3, max_attempts=5)
        coord.start()
        with self._get(coord, "/work") as r:
            first = combo_from_dict(json.loads(r.read()))
        assert first.attempt == 1
        _wait_until(lambda: not coord._in_progress)  # A timed out, combo re-queued
        with self._get(coord, "/work") as r:
            second = combo_from_dict(json.loads(r.read()))
        assert second.attempt == 2
        body = json.dumps({"name": "c", "error": "late", "attempt": first.attempt}).encode()
        with self._post(coord, "/fail", body) as r:
            assert json.loads(r.read())["note"] == "stale attempt"
        assert "c" in coord._in_progress
        assert coord._attempts["c"] == 2
        # The live owner can still report its own failure.
        body = json.dumps({"name": "c", "error": "real", "attempt": second.attempt}).encode()
        with self._post(coord, "/fail", body):
            pass
        assert "c" not in coord._in_progress
        coord.stop()

    def test_dispatch_carries_run_id_and_status_exposes_it(self):
        coord = self._start_coord([_make_combo("r")])
        with self._get(coord, "/work") as r:
            spec = combo_from_dict(json.loads(r.read()))
        assert spec.run_id == coord._run_id != ""
        assert self._status(coord)["run_id"] == coord._run_id
        coord.stop()

    def test_max_attempts_must_be_positive(self):
        with pytest.raises(ValueError):
            Coordinator([_make_combo("x")], token=_TEST_TOKEN, max_attempts=0)


# ---------------------------------------------------------------------------
# Worker game filter (unit tests — no real coordinator needed)
# ---------------------------------------------------------------------------


class TestWorkerGameFilter:
    """Unit tests for the worker --game filtering logic via run_worker internals."""

    def test_combo_spec_game_field_default(self):
        """ComboSpec.game defaults to 'tmnf' for backward compatibility."""
        spec = ComboSpec(name="x", track="y", training_params={}, reward_params={})
        assert spec.game == "tmnf"

    def test_combo_spec_game_field_explicit(self):
        """ComboSpec.game can be set to any supported game."""
        for game in ("tmnf", "sc2", "torcs", "beamng", "car_racing"):
            spec = ComboSpec(name="x", track="y", training_params={}, reward_params={}, game=game)
            assert spec.game == game

    def test_combo_spec_round_trip_preserves_game(self):
        """game field survives combo_to_dict / combo_from_dict round-trip."""
        for game in ("tmnf", "sc2", "torcs", "beamng", "car_racing"):
            spec = ComboSpec(name="n", track="t", training_params={}, reward_params={}, game=game)
            recovered = combo_from_dict(combo_to_dict(spec))
            assert recovered.game == game


# ---------------------------------------------------------------------------
# Worker robustness (issue #535): auth failure, failure reports, result retry
# ---------------------------------------------------------------------------


class TestWorkerRobustness:
    @pytest.fixture
    def coord_factory(self):
        started: list[Coordinator] = []

        def make(combos, **kw):
            coord = Coordinator(combos, token=_TEST_TOKEN, port=0, **kw)
            coord.start()
            time.sleep(0.05)
            started.append(coord)
            return coord

        yield make
        for c in started:
            c.stop()

    @pytest.fixture
    def fake_training(self, monkeypatch, tmp_path):
        """Replace everything run_worker needs from a live game; returns a state dict."""
        import framework.game_adapter as game_adapter
        import framework.training as training
        import grid_search

        class _FakeAdapter:
            def build_game_spec(self, *a, **k):
                return None

            def build_probe(self, *a, **k):
                return None

            def build_warmup(self, *a, **k):
                return None

        state = {"calls": 0, "raise": None}

        def fake_train_rl(**kwargs):
            state["calls"] += 1
            if state["raise"] is not None:
                raise state["raise"]
            return _make_experiment_data_dict("ignored")

        monkeypatch.setitem(game_adapter.GAME_ADAPTERS, "tmnf", _FakeAdapter)
        monkeypatch.setattr(training, "train_rl", fake_train_rl)
        monkeypatch.setattr(grid_search, "_setup_experiment_dir", lambda *a, **k: (str(tmp_path), "w.yaml", "r.yaml"))
        monkeypatch.setattr(grid_search, "_build_policy_params", lambda t: {})
        import distributed.worker as worker

        monkeypatch.setattr(worker, "_RETRY_BACKOFF_S", 0.0)
        return state

    def _run(self, coord, tmp_path, token=_TEST_TOKEN, **kw):
        from distributed.worker import run_worker

        run_worker(
            coordinator_url=f"http://localhost:{coord.port}",
            token=token,
            worker_id="w1",
            heartbeat_interval=60.0,
            no_interrupt=True,
            re_initialize=False,
            pending_dir=str(tmp_path / "pending"),
            **kw,
        )

    @staticmethod
    def _bc_combo(tmp_path):
        """A combo of a grid with a BC warm start, and the coordinator's BC directory."""
        import dataclasses

        from grid_search import _bc_file_hashes

        bc = tmp_path / "bc"
        bc.mkdir()
        (bc / "policy_weights.yaml").write_text("bc: weights\n")
        return dataclasses.replace(_make_combo("a"), bc_files=_bc_file_hashes(str(bc))), bc

    @staticmethod
    def _spy_warm_start(monkeypatch) -> list:
        import contextlib

        import grid_search

        applied = []

        @contextlib.contextmanager
        def _spy(game_spec, bc_warmstart_dir, re_initialize):
            applied.append(bc_warmstart_dir)
            yield game_spec

        monkeypatch.setattr(grid_search, "_warm_started", _spy)
        return applied

    @pytest.mark.parametrize(
        "directory, match",
        [
            (None, "restart the worker with --bc-warmstart-dir"),
            ("missing", "No BC weight files"),
            ("other", "these files differ: policy_weights.yaml"),
        ],
    )
    def test_worker_without_the_bc_weights_refuses_the_combo(
        self, directory, match, coord_factory, fake_training, tmp_path
    ):
        from distributed.worker import BCWarmStartError

        combo, _ = self._bc_combo(tmp_path)
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "policy_weights.yaml").write_text("other: weights\n")
        coord = coord_factory([combo], max_attempts=1, refusal_timeout=1.0)

        with pytest.raises(BCWarmStartError, match=match):
            self._run(coord, tmp_path, bc_warmstart_dir=str(tmp_path / directory) if directory else None)

        assert fake_training["calls"] == 0
        assert coord.failed_runs() == {}  # not an attempt (#747)
        assert self._wait(coord) == []  # no other worker comes
        assert "w1: " in coord.failed_runs()["a"] and "--bc-warmstart-dir" in coord.failed_runs()["a"]

    @staticmethod
    def _wait(coord) -> list:
        """``wait_for_all`` with a limit."""
        done: list = []
        thread = threading.Thread(target=lambda: done.append(coord.wait_for_all()), daemon=True)
        thread.start()
        thread.join(20.0)
        assert done, "the grid did not finish"
        return done[0]

    def test_three_refusals_then_a_good_worker_succeeds(self, coord_factory, fake_training, tmp_path, monkeypatch):
        from distributed.worker import BCWarmStartError

        combo, bc = self._bc_combo(tmp_path)
        coord = coord_factory([combo], max_attempts=3)
        self._spy_warm_start(monkeypatch)

        for _ in range(3):
            with pytest.raises(BCWarmStartError):
                self._run(coord, tmp_path)
        self._run(coord, tmp_path, bc_warmstart_dir=str(bc))

        assert coord.failed_runs() == {} and fake_training["calls"] == 1
        assert [name for name, _ in self._wait(coord)] == ["a"]

    def test_only_refusing_workers_end_the_grid_naming_them(self, coord_factory, fake_training, tmp_path):
        from distributed.worker import BCWarmStartError, run_worker

        combo, _ = self._bc_combo(tmp_path)
        coord = coord_factory([combo, dataclasses.replace(combo, name="b")], refusal_timeout=1.0)

        for worker_id in ("vm-1", "vm-2", "vm-3", "vm-1"):  # one restarts
            with pytest.raises(BCWarmStartError):
                run_worker(
                    f"http://localhost:{coord.port}",
                    _TEST_TOKEN,
                    worker_id,
                    heartbeat_interval=60.0,
                    no_interrupt=True,
                    re_initialize=False,
                    pending_dir=str(tmp_path / "pending"),
                )

        assert self._wait(coord) == []
        failed = coord.failed_runs()
        assert set(failed) == {"a", "b"}
        assert all(f"vm-{i}: this grid starts from BC weights" in failed["a"] for i in (1, 2, 3))

    def test_a_worker_of_an_earlier_version_refusing_uses_no_attempt(self, coord_factory, tmp_path):
        """It sends no ``refused`` field, only the exception's name."""
        combo, _ = self._bc_combo(tmp_path)
        coord = coord_factory([combo], max_attempts=1)
        self._fail_once(coord, {"name": "a", "error": "BCWarmStartError: no weights here"})
        assert coord.failed_runs() == {}
        assert coord._build_status_payload()["queued"] == 1

    def test_a_refusal_does_not_reuse_the_attempt_number(self, coord_factory, tmp_path):
        """A repeated /fail of the refused dispatch must not evict the next one."""
        combo, _ = self._bc_combo(tmp_path)
        coord = coord_factory([combo], max_attempts=1)
        body = {"name": "a", "error": "no weights", "refused": True, "attempt": 1}
        self._fail_once(coord, body)
        assert self._take(coord)["attempt"] == 2
        assert self._post(coord, "/fail", body)["note"] == "stale attempt"
        outcome = self._post(coord, "/fail", {"name": "a", "error": "crashed", "attempt": 2})
        assert outcome["outcome"] == "failed after 1 attempts"

    def test_a_refusal_of_a_grid_without_bc_is_counted(self, coord_factory):
        coord = coord_factory([_make_combo("a")], max_attempts=1)
        self._fail_once(coord, {"name": "a", "error": "x", "refused": True})
        assert coord.failed_runs() == {"a": "x"}

    def test_a_heartbeat_stops_the_refusal_timeout(self, coord_factory, tmp_path):
        combo, _ = self._bc_combo(tmp_path)
        coord = coord_factory([combo, dataclasses.replace(combo, name="b")], refusal_timeout=1.0)
        self._fail_once(coord, {"name": "a", "error": "no weights", "refused": True})
        assert coord._refusing_since is not None
        self._take(coord)
        self._post(coord, "/heartbeat", {"name": "a", "worker_id": "good"})
        assert coord._refusing_since is None

    @staticmethod
    def _request(coord, path, body=None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {_TEST_TOKEN}", "X-Worker-Id": "w1"}
        request = urllib.request.Request(f"http://localhost:{coord.port}{path}", data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())

    def _take(self, coord) -> dict:
        return self._request(coord, "/work")

    def _post(self, coord, path, body) -> dict:
        return self._request(coord, path, body)

    def _fail_once(self, coord, body) -> None:
        self._take(coord)
        self._post(coord, "/fail", body)

    def test_a_refusing_worker_uses_no_attempt_and_leaves_the_combo_for_another(
        self, coord_factory, fake_training, tmp_path, monkeypatch
    ):
        from distributed.worker import BCWarmStartError

        combo, bc = self._bc_combo(tmp_path)
        coord = coord_factory([combo], max_attempts=1)
        applied = self._spy_warm_start(monkeypatch)

        with pytest.raises(BCWarmStartError):
            self._run(coord, tmp_path)
        assert coord.failed_runs() == {}
        self._run(coord, tmp_path, bc_warmstart_dir=str(bc))

        assert applied == [str(bc)] and fake_training["calls"] == 1
        assert len(coord.wait_for_all()) == 1

    def test_a_grid_without_bc_ignores_the_flag(self, coord_factory, fake_training, tmp_path, monkeypatch):
        applied = self._spy_warm_start(monkeypatch)

        self._run(coord_factory([_make_combo("a")]), tmp_path, bc_warmstart_dir="bc")

        assert applied == [None] and fake_training["calls"] == 1

    def test_the_bc_field_is_left_out_of_other_grids(self, tmp_path):
        combo, _ = self._bc_combo(tmp_path)
        assert "bc_files" not in combo_to_dict(_make_combo("a"))
        assert combo_from_dict(combo_to_dict(combo)) == combo

    def test_cli_hands_the_bc_directory_to_the_worker(self, monkeypatch):
        import distributed.worker as worker

        seen = {}
        argv = ["worker", "--coordinator", "http://x", "--token", "t", "--bc-warmstart-dir", "the-dir"]
        monkeypatch.setattr("sys.argv", argv)
        monkeypatch.setattr(worker, "run_worker", lambda **kwargs: seen.update(kwargs))

        worker.main()

        assert seen["bc_warmstart_dir"] == "the-dir"

        def refuse(**_kwargs):
            raise worker.BCWarmStartError("no weights")

        monkeypatch.setattr(worker, "run_worker", refuse)
        with pytest.raises(SystemExit) as stopped:
            worker.main()
        assert stopped.value.code == 1

    def test_wrong_token_stops_worker(self, coord_factory, fake_training, tmp_path):
        coord = coord_factory([_make_combo("a")])
        with pytest.raises(PermissionError):
            self._run(coord, tmp_path, token="wrong")
        assert fake_training["calls"] == 0

    def test_failing_combo_is_reported_and_grid_finishes(self, coord_factory, fake_training, tmp_path):
        fake_training["raise"] = RuntimeError("game crashed")
        coord = coord_factory([_make_combo("a")], max_attempts=2)
        self._run(coord, tmp_path)
        assert fake_training["calls"] == 2
        assert coord._done_event.is_set()
        assert "RuntimeError: game crashed" in coord.failed_runs()["a"]

    def test_refused_experiment_folder_is_reported(self, coord_factory, fake_training, tmp_path, monkeypatch):
        import grid_search

        def refuse(*a, **k):
            raise ValueError("weights were saved with other options")

        monkeypatch.setattr(grid_search, "_setup_experiment_dir", refuse)
        coord = coord_factory([_make_combo("a")], max_attempts=1)
        self._run(coord, tmp_path)
        assert fake_training["calls"] == 0
        assert "weights were saved with" in coord.failed_runs()["a"]

    def test_result_post_is_retried_with_backoff(self, coord_factory, fake_training, tmp_path, monkeypatch):
        import urllib.error

        import distributed.worker as worker

        real_post = worker._http_post
        failures = {"left": 2}

        def flaky_post(url, body, headers=None):
            if url.endswith("/result") and failures["left"] > 0:
                failures["left"] -= 1
                raise urllib.error.URLError("connection reset")
            return real_post(url, body, headers)

        monkeypatch.setattr(worker, "_http_post", flaky_post)
        coord = coord_factory([_make_combo("a")])
        self._run(coord, tmp_path)
        assert fake_training["calls"] == 1  # trained once, not re-queued
        assert [n for n, _ in coord.wait_for_all()] == ["a"]
        assert not (tmp_path / "pending" / "a.json").exists()

    def test_undeliverable_result_stays_on_disk_and_is_reposted(self, coord_factory, tmp_path):
        from distributed.worker import _flush_pending, _post_with_retry, _save_pending

        coord = coord_factory([_make_combo("a")])
        base = f"http://localhost:{coord.port}"
        headers = {"Authorization": f"Bearer {_TEST_TOKEN}", "X-Worker-Id": "w1"}
        pending = str(tmp_path / "pending")
        payload = ResultPayload(name="a", data_json=experiment_to_json(_make_experiment_data_dict("a")))
        path = _save_pending(pending, "a", json.dumps(result_to_dict(payload)), run_id=coord._run_id)

        # Unreachable coordinator: file is kept, nothing raised.
        _flush_pending("http://localhost:1", headers, pending)
        assert os.path.exists(path)

        _flush_pending(base, headers, pending)
        assert not os.path.exists(path)
        assert coord._done_event.is_set()
        assert _post_with_retry("http://localhost:1/x", {}, headers, attempts=2, backoff_s=0.0) is None

    def test_rejected_pending_result_is_discarded(self, coord_factory, tmp_path):
        from distributed.worker import _flush_pending, _save_pending

        coord = coord_factory([_make_combo("a")])
        headers = {"Authorization": f"Bearer {_TEST_TOKEN}"}
        pending = str(tmp_path / "pending")
        payload = ResultPayload(name="other_grid", data_json=experiment_to_json(_make_experiment_data_dict("x")))
        path = _save_pending(pending, "other_grid", json.dumps(result_to_dict(payload)), run_id=coord._run_id)
        _flush_pending(f"http://localhost:{coord.port}", headers, pending)
        assert not os.path.exists(path)  # 400 unknown combo can never succeed

    def test_non_400_rejection_keeps_saved_result(self, monkeypatch, tmp_path):
        """403 / 404 are configuration errors; the finished run must survive them."""
        import distributed.worker as worker

        for code in (403, 404):
            monkeypatch.setattr(worker, "_http_post", lambda url, body, headers=None, c=code: (c, b""))
            monkeypatch.setattr(
                worker, "_http_get", lambda url, headers=None: (200, json.dumps({"run_id": "R"}).encode())
            )
            pending = str(tmp_path / f"p{code}")
            path = worker._save_pending(pending, "a", "{}", run_id="R")
            worker._flush_pending("http://x", {}, pending)
            assert os.path.exists(path), code

    def test_pending_result_from_other_run_is_discarded_not_posted(self, monkeypatch, tmp_path):
        import distributed.worker as worker

        posted = []
        monkeypatch.setattr(worker, "_http_post", lambda url, body, headers=None: posted.append(url) or (200, b""))
        monkeypatch.setattr(
            worker, "_http_get", lambda url, headers=None: (200, json.dumps({"run_id": "NEW"}).encode())
        )
        pending = str(tmp_path / "p")
        path = worker._save_pending(pending, "a", "{}", run_id="OLD")
        worker._flush_pending("http://x", {}, pending)
        assert posted == []
        assert not os.path.exists(path)

    def test_pending_names_do_not_collide_and_dir_is_bounded(self, tmp_path):
        import distributed.worker as worker

        assert worker._pending_path("d", "a/b") != worker._pending_path("d", "a_b")
        pending = str(tmp_path / "p")
        for i in range(worker._MAX_PENDING_FILES + 5):
            worker._save_pending(pending, f"combo{i}", "{}", run_id="R")
        assert len(os.listdir(pending)) == worker._MAX_PENDING_FILES

    def test_403_stops_worker(self, monkeypatch):
        import io
        import urllib.error

        import distributed.worker as worker

        def raise_403(*a, **k):
            raise urllib.error.HTTPError("u", 403, "Forbidden", {}, io.BytesIO(b""))

        monkeypatch.setattr(worker.urllib.request, "urlopen", raise_403)
        with pytest.raises(PermissionError, match="403"):
            worker._http_get("http://x/work")
        with pytest.raises(PermissionError, match="403"):
            worker._http_post("http://x/result", {})

    def test_post_with_retry_stops_on_client_error(self):
        import distributed.worker as worker

        calls = []

        def fake_post(url, body, headers=None):
            calls.append(url)
            return 400, b""

        orig = worker._http_post
        worker._http_post = fake_post
        try:
            assert worker._post_with_retry("u", {}, {}, attempts=5, backoff_s=0.0) == 400
        finally:
            worker._http_post = orig
        assert len(calls) == 1
