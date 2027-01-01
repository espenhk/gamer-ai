"""TMNF medal times: registry, replay reader and finish-time plots (issue #726)."""

from __future__ import annotations

import matplotlib
import pytest
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from games.tmnf.long_run_plots import LAP_TIME_NOTE, annotate_finish_times
from games.tmnf.tools import medal_times
from games.tmnf.tools.gbx_replay import parse_replay

_A03 = {"bronze": 28.61, "silver": 22.29, "gold": 19.84, "author": 18.75}


def test_registry_holds_what_the_shipped_replays_say():
    registry = yaml.safe_load(medal_times.TRACK_REGISTRY.read_text())
    assert registry
    for track, entry in registry.items():
        source = medal_times.TMNF_DIR / entry["source_replay"]
        assert entry["medal_times_s"] == medal_times.read_medal_times(source), track
    assert registry["a03"]["medal_times_s"] == _A03


def test_lookup_by_either_track_name():
    assert medal_times.track_medal_times("a03") == _A03
    assert medal_times.track_medal_times("a03_centerline") == _A03
    assert medal_times.track_medal_times("unknown") is None
    assert medal_times.track_medal_times("") is None


def test_unreadable_replay_leaves_the_entry_alone(tmp_path):
    broken = tmp_path / "broken.Replay.Gbx"
    broken.write_bytes(b"not a replay")
    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.dump({"b01": {"source_replay": str(broken)}}))
    assert medal_times.read_medal_times(broken) is None
    assert medal_times.update_registry(registry) == {"b01": None}
    assert yaml.safe_load(registry.read_text()) == {"b01": {"source_replay": str(broken)}}


def test_damaged_map_body_does_not_stop_the_update(tmp_path):
    data = bytearray((medal_times.TMNF_DIR / "replays" / "a04_acrobatic_centerline.Gbx").read_bytes())
    data[13414:13418] = b"\xff" * 4  # inside the compressed body
    damaged = tmp_path / "damaged.Replay.Gbx"
    damaged.write_bytes(data)
    with pytest.raises(ValueError, match="LZO"):
        parse_replay(bytes(data))
    good = medal_times.TMNF_DIR / "replays" / "a03_centerline.Replay.Gbx"
    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.dump({"b01": {"source_replay": str(damaged)}, "b02": {"source_replay": str(good)}}))
    assert medal_times.update_registry(registry) == {"b01": None, "b02": _A03}
    assert yaml.safe_load(registry.read_text())["b02"]["medal_times_s"] == _A03


def test_pb_label_moves_off_a_medal_line(tmp_path, monkeypatch):
    from games.tmnf import long_run_plots
    from tests.long_run_fixture import make_long_run

    kept = []
    close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: kept.append(fig))
    data = make_long_run(300, trace_every=10)
    best = min(s.finish_time_s for s in data.greedy_sims if s.finish_time_s is not None)
    # One medal just below the personal best, where the label goes by default.
    monkeypatch.setattr(long_run_plots, "track_medal_times", lambda track: {"gold": best - 0.6})
    long_run_plots.plot_finish_progression(data, str(tmp_path))
    ax = kept[0].axes[1]
    kept[0].canvas.draw()
    label = next(t for t in ax.texts if t.get_text().startswith("PB "))
    box = label.get_window_extent()
    line_y = ax.transData.transform((1, best - 0.6))[1]
    assert not box.y0 <= line_y <= box.y1
    close(kept[0])


def _annotated(track, ylim, best):
    fig, ax = plt.subplots()
    ax.set_ylim(*ylim)
    annotate_finish_times(ax, track, best)
    lines = sorted(float(line.get_ydata()[0]) for line in ax.get_lines())
    labels = {line.get_label() for line in ax.get_lines()}
    assert labels <= {f"{name} {value:.2f} s" for name, value in _A03.items()}
    result = ax.get_ylim(), lines, ax.get_xlabel()
    plt.close(fig)
    return result


def test_medals_in_range_are_drawn():
    ylim, lines, label = _annotated("a03_centerline", (18.0, 30.0), 19.0)
    assert ylim == (18.0, 30.0)
    assert lines == sorted(_A03.values())
    assert LAP_TIME_NOTE in label and "off this scale" not in label


def test_range_grows_only_to_a_close_next_medal():
    # Best 20.5 s: gold (19.84) is the next step and close enough to show.
    (lo, hi), lines, label = _annotated("a03", (20.0, 23.0), 20.5)
    assert lo < 19.84 and hi == 23.0
    assert lines == [19.84, 22.29]
    assert "author 18.75 s" in label and "bronze 28.61 s" in label


def test_far_medals_are_listed_without_squashing_the_times():
    ylim, lines, label = _annotated("a03", (40.0, 44.0), 40.5)
    assert ylim == (40.0, 44.0)
    assert lines == []
    for name, value in _A03.items():
        assert f"{name} {value:.2f} s" in label


def test_track_without_medals_gets_only_the_note():
    ylim, lines, label = _annotated("unknown", (10.0, 20.0), 12.0)
    assert ylim == (10.0, 20.0) and lines == []
    assert LAP_TIME_NOTE in label


def test_task_metrics_and_finish_progression_have_the_medal_lines(tmp_path, monkeypatch):
    from games.tmnf import analytics, long_run_plots
    from tests.long_run_fixture import make_long_run

    seen = {}

    def _keep(fig=None):
        seen[fig.get_suptitle() or fig.axes[0].get_title()] = fig

    close = plt.close
    monkeypatch.setattr(plt, "close", _keep)
    data = make_long_run(300, trace_every=10)
    long_run_plots.plot_finish_progression(data, str(tmp_path))
    analytics.plot_task_metrics(
        data, str(tmp_path), annotate_finish_times=lambda ax, best: annotate_finish_times(ax, data.track, best)
    )
    axes = [ax for fig in seen.values() for ax in fig.axes if LAP_TIME_NOTE in ax.get_xlabel()]
    assert len(axes) == 2
    for fig in seen.values():
        close(fig)


def test_report_passes_the_track_to_task_metrics(tmp_path, monkeypatch):
    from games.tmnf import analytics
    from tests.long_run_fixture import make_long_run

    tracks = []
    monkeypatch.setattr(analytics, "annotate_finish_times", lambda ax, track, best: tracks.append(track))
    data = make_long_run(60, trace_every=1)
    if not any(s.finish_time_s is not None for s in data.greedy_sims):
        pytest.fail("fixture has no finishes")
    analytics.save_experiment_results(data, str(tmp_path))
    assert tracks == ["a03"]
