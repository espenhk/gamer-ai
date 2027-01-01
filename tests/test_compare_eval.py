"""Tests for framework/compare_eval.py (issue #724): paired comparison of two per-episode files."""

import json

import pytest

from framework import compare_eval
from framework.compare_eval import CompareError, compare, load_episodes

_SETTINGS = {"map_name": "MoveToBeacon", "step_mul": 8, "fn_subset": [0, 1, 2]}


def _jsonl(path, scores, settings=_SETTINGS, **extra):
    rows = [{"game": "sc2", "seed": 100 + i, "score": s, "settings": settings, **extra} for i, s in enumerate(scores)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _eval_file(path, scores, **extra):
    """The shape ``framework.evaluate.eval_saved_policy`` writes for CarRacing."""
    rows = [
        {
            "seed": 1_000_000_000 + i,
            "steps": 1000,
            "reward": -1.0,  # shaped: must not be the compared field
            "termination_reason": "time_limit",
            "native_return": s,
            "standard_score": s,
            "standard_score_estimated": False,
            "lap_completed": False,
        }
        for i, s in enumerate(scores)
    ]
    document = {
        "game": "car_racing",
        "experiment_dir": "experiments/x",
        "policy_type": "cmaes",
        "model": "champion",
        "code_version": "v1",
        "first_seed": 1_000_000_000,
        "summary": {"episodes": len(rows)},
        "episodes": rows,
        **extra,
    }
    path.write_text(json.dumps(document, indent=2))
    return path


def _compare(a, b, **kwargs):
    return compare(load_episodes(a), load_episodes(b), **kwargs)


def test_paired_arithmetic_against_a_hand_computed_case(tmp_path):
    # B - A = +3, 0, -1, +4, 0: mean 1.2; squared deviations 3.24+1.44+4.84+7.84+1.44 = 18.8,
    # sample variance 4.7, SE = sqrt(4.7 / 5).
    a = _jsonl(tmp_path / "a", [10, 20, 30, 40, 50])
    b = _jsonl(tmp_path / "b", [13, 20, 29, 44, 50])
    r = _compare(a, b)
    assert r["episodes"] == 5
    assert (r["a"]["mean"], r["b"]["mean"]) == (30.0, pytest.approx(31.2))
    assert r["a"]["std"] == pytest.approx(250.0**0.5)  # sample: 1000 / 4
    assert r["b"]["std"] == pytest.approx(244.7**0.5)  # 978.8 / 4
    assert r["difference_b_minus_a"] == pytest.approx(1.2)
    assert r["standard_error"] == pytest.approx((4.7 / 5) ** 0.5)
    assert r["difference_in_se"] == pytest.approx(1.2 / (4.7 / 5) ** 0.5)
    assert (r["higher"], r["same"], r["lower"]) == (2, 2, 1)
    assert "verdict" not in r and "warnings" not in r


def test_rows_are_matched_by_seed_not_by_order(tmp_path):
    a = _jsonl(tmp_path / "a", [1, 2, 3])
    b = tmp_path / "b"
    b.write_text("\n".join(reversed(a.read_text().splitlines())))
    assert _compare(a, b)["same"] == 3


def test_identical_files_have_no_difference_in_se_units(tmp_path):
    a = _jsonl(tmp_path / "a", [1, 2, 3])
    r = _compare(a, a, threshold_se=2.0)
    assert (r["difference_in_se"], r["standard_error"], r["verdict"]) == (None, 0.0, "FAIL")


def test_threshold_is_in_standard_errors(tmp_path):
    a = _jsonl(tmp_path / "a", [10, 20, 30, 40, 50])
    b = _jsonl(tmp_path / "b", [13, 20, 29, 44, 50])  # 1.24 SE
    assert _compare(a, b, threshold_se=1.0)["verdict"] == "PASS"
    assert _compare(a, b, threshold_se=2.0)["verdict"] == "FAIL"


def test_mismatched_seed_sets_are_refused_whichever_side_has_more(tmp_path):
    three = _jsonl(tmp_path / "three", [1, 2, 3])
    two = _jsonl(tmp_path / "two", [1, 2])
    with pytest.raises(CompareError, match="only in A: 102"):
        _compare(three, two)
    with pytest.raises(CompareError, match="only in B: 102"):
        _compare(two, three)


def test_repeated_seed_and_mixed_settings_are_refused(tmp_path):
    a = _jsonl(tmp_path / "a", [1, 2])
    twice = tmp_path / "twice"
    twice.write_text(a.read_text() * 2)
    with pytest.raises(CompareError, match="more than one row for seed 100, 101"):
        load_episodes(twice)
    mixed = tmp_path / "mixed"
    mixed.write_text(a.read_text() + _jsonl(tmp_path / "b", [1], settings={"step_mul": 1}).read_text())
    with pytest.raises(CompareError, match="different settings"):
        load_episodes(mixed)


def test_differing_settings_are_named_and_can_be_allowed_by_name(tmp_path):
    a = _jsonl(tmp_path / "a", [1, 2])
    b = _jsonl(tmp_path / "b", [2, 3], settings={**_SETTINGS, "step_mul": 1, "fn_subset": [0]})
    with pytest.raises(CompareError, match=r"fn_subset: A=\[0, 1, 2\], B=\[0\]; step_mul: A=8, B=1"):
        _compare(a, b)
    with pytest.raises(CompareError, match="step_mul"):
        _compare(a, b, allow_different=("fn_subset",))
    r = _compare(a, b, allow_different=("fn_subset", "step_mul"))
    assert r["allowed_setting_differences"]["step_mul"] == {"a": 8, "b": 1}


def test_carracing_eval_output_compares_the_standard_score(tmp_path):
    a = _eval_file(tmp_path / "a.json", [100.0, 200.0], settings={"track": "car_racing"})
    b = _eval_file(tmp_path / "b.json", [150.0, 190.0], settings={"track": "car_racing"}, code_version="v2")
    r = _compare(a, b)
    assert r["score_key"] == "standard_score"
    assert (r["difference_b_minus_a"], r["higher"], r["lower"]) == (20.0, 1, 1)
    assert (r["a"]["code_version"], r["b"]["code_version"]) == (["v1"], ["v2"])
    assert "warnings" not in r


def test_eval_output_without_settings_is_compared_with_a_warning(tmp_path):
    old = _eval_file(tmp_path / "old.json", [1.0, 2.0])
    new = _eval_file(tmp_path / "new.json", [1.0, 3.0], settings={"track": "car_racing"})
    assert "records no settings" in _compare(old, new)["warnings"][0]
    short = _eval_file(tmp_path / "short.json", [1.0, 2.0], summary={"note": "episodes were 60 s"})
    with pytest.raises(CompareError, match="setting_note"):
        _compare(old, short)


def test_different_games_are_refused(tmp_path):
    a = _jsonl(tmp_path / "a", [1, 2])
    b = _eval_file(tmp_path / "b.json", [1.0, 2.0])
    b_rows = json.loads(b.read_text())
    for i, row in enumerate(b_rows["episodes"]):
        row["seed"] = 100 + i
    b.write_text(json.dumps(b_rows))
    with pytest.raises(CompareError, match="score fields differ"):
        _compare(a, b)
    with pytest.raises(CompareError, match="game: A='sc2', B='car_racing'"):
        compare(load_episodes(a, "score"), {**load_episodes(b), "score_key": "score"})


def test_shaped_reward_is_only_compared_on_request(tmp_path):
    path = tmp_path / "a"
    path.write_text("".join(json.dumps({"seed": i, "reward": i}) + "\n" for i in range(2)))
    with pytest.raises(CompareError, match="--score-key"):
        load_episodes(path)
    assert load_episodes(path, "reward")["scores"] == {0: 0.0, 1: 1.0}


def test_command_prints_and_writes_json_and_refuses_overwrite(tmp_path, capsys):
    a = _jsonl(tmp_path / "a", [10, 20])
    b = _jsonl(tmp_path / "b", [11, 25])
    out = tmp_path / "comparison.json"
    compare_eval.main([str(a), str(b), "--out", str(out)])
    assert json.loads(capsys.readouterr().out) == json.loads(out.read_text())

    with pytest.raises(SystemExit) as error:
        compare_eval.main([str(a), str(b), "--out", str(out)])
    assert error.value.code == 2
    assert "never overwritten" in capsys.readouterr().err

    with pytest.raises(SystemExit) as error:
        compare_eval.main([str(b), str(a), "--threshold-se", "2"])
    assert error.value.code == 1
