"""Paired comparison of two per-episode evaluation files.

Usage::

    python -m framework.compare_eval <a> <b> [--out comparison.json] [--threshold-se X]

A file is either JSON lines, one object per episode with ``seed`` and ``score``
(``python -m games.sc2.benchmark score --seeds``), or the JSON that
``main.py <experiment> --eval`` writes, with its rows under ``episodes``.

Episodes are matched by seed.  The difference is B minus A, so "higher" counts
seeds on which B scored more than A.  Files whose seeds or score-affecting
settings differ are refused.  Exit code: 0, or 1 when ``--threshold-se`` was
given and B did not pass it; 2 when the files cannot be compared.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Game scores, never a shaped training reward.
_SCORE_KEYS = ("score", "standard_score")
# How many differing seeds or rows an error names.
_MAX_LISTED = 5


class CompareError(ValueError):
    """The two files cannot be compared."""


def _listed(values) -> str:
    values = sorted(values)
    more = f", and {len(values) - _MAX_LISTED} more" if len(values) > _MAX_LISTED else ""
    return ", ".join(map(str, values[:_MAX_LISTED])) + more


def load_episodes(path: str | Path, score_key: str | None = None) -> dict:
    """Read a per-episode file into ``{scores: {seed: score}, settings, ...}``."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CompareError(f"Cannot read {path}: {exc}") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    if isinstance(document, dict) and isinstance(document.get("episodes"), list):
        rows = document["episodes"]
        settings = {"game": document.get("game")}
        settings.update(document.get("settings") or {})
        settings["setting_note"] = (document.get("summary") or {}).get("note")
        recorded = "settings" in document
        headers = [document]
    else:
        try:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise CompareError(f"{path} is neither JSON lines nor an --eval result: {exc}") from exc
        if not rows or not all(isinstance(r, dict) for r in rows):
            raise CompareError(f"{path} holds no episode rows")
        per_row = [{"game": r.get("game"), **(r.get("settings") or {})} for r in rows]
        settings = per_row[0]
        if any(s != settings for s in per_row):
            raise CompareError(f"{path} mixes rows played under different settings")
        if len({r.get("policy_sha256") for r in rows}) > 1:
            raise CompareError(f"{path} mixes rows of different policies")
        recorded = "settings" in rows[0]
        headers = rows

    if not rows or not all(isinstance(r, dict) and "seed" in r for r in rows):
        raise CompareError(f"{path} has episode rows without a seed")
    key = score_key or next((k for k in _SCORE_KEYS if all(k in r for r in rows)), None)
    if key is None or not all(key in r for r in rows):
        wanted = f"{score_key!r}" if score_key else f"{' or '.join(_SCORE_KEYS)} (or pass --score-key)"
        raise CompareError(f"{path}: not every episode row has {wanted}")

    scores: dict = {}  # bounded by the file
    repeated = []
    for row in rows:
        if row["seed"] in scores:
            repeated.append(row["seed"])
        scores[row["seed"]] = float(row[key])
    if repeated:
        raise CompareError(f"{path} has more than one row for seed {_listed(set(repeated))}")
    if not all(np.isfinite(v) for v in scores.values()):
        raise CompareError(f"{path} has a score that is not a number")
    return {
        "path": str(path),
        "scores": scores,
        "score_key": key,
        "settings": settings,
        "settings_recorded": recorded,
        "code_version": sorted({str(h["code_version"]) for h in headers if h.get("code_version")}),
        "estimated": sum(bool(r.get("standard_score_estimated")) for r in rows) if key == "standard_score" else 0,
    }


def _setting_differences(a: dict, b: dict) -> dict:
    """``{name: (value_a, value_b)}`` for the settings that differ.

    A file written before settings were recorded is compared on its game and
    length note only.
    """
    sa, sb = a["settings"], b["settings"]
    keys = set(sa) | set(sb)
    if not (a["settings_recorded"] and b["settings_recorded"]):
        keys = {"game", "setting_note"} & keys
    return {k: (sa.get(k), sb.get(k)) for k in sorted(keys) if sa.get(k) != sb.get(k)}


def compare(
    a: dict,
    b: dict,
    threshold_se: float | None = None,
    allow_different: tuple[str, ...] = (),
) -> dict:
    """Compare two :func:`load_episodes` results seed by seed (difference: B - A)."""
    only_a = a["scores"].keys() - b["scores"].keys()
    only_b = b["scores"].keys() - a["scores"].keys()
    if only_a or only_b:
        parts = [f"only in {name}: {_listed(seeds)}" for name, seeds in (("A", only_a), ("B", only_b)) if seeds]
        raise CompareError(f"The seed sets differ ({'; '.join(parts)}).")
    if a["score_key"] != b["score_key"]:
        raise CompareError(f"The score fields differ: {a['score_key']!r} in A, {b['score_key']!r} in B.")
    differences = _setting_differences(a, b)
    refused = {k: v for k, v in differences.items() if k not in allow_different}
    if refused:
        named = "; ".join(f"{k}: A={va!r}, B={vb!r}" for k, (va, vb) in refused.items())
        raise CompareError(f"Score-affecting settings differ ({named}).")

    seeds = sorted(a["scores"])
    if len(seeds) < 2:
        raise CompareError("Need at least 2 episodes for a standard error.")
    x = np.array([a["scores"][s] for s in seeds])
    y = np.array([b["scores"][s] for s in seeds])
    d = y - x
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    warnings = []
    if not (a["settings_recorded"] and b["settings_recorded"]):
        warnings.append(
            "a file records no settings: only the game and CarRacing's episode-length note could be checked"
        )
    for name, side in (("A", a), ("B", b)):
        if side["estimated"]:
            warnings.append(f"{side['estimated']} standard scores in {name} are estimates")

    def _side(data: dict, values: np.ndarray) -> dict:
        return {
            "file": data["path"],
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "code_version": data["code_version"],
        }

    result = {
        "episodes": len(seeds),
        "score_key": a["score_key"],
        "a": _side(a, x),
        "b": _side(b, y),
        "difference_b_minus_a": diff,
        "standard_error": se,
        # Undefined when every seed differs by the same amount.
        "difference_in_se": diff / se if se > 0 else None,
        "higher": int((d > 0).sum()),
        "same": int((d == 0).sum()),
        "lower": int((d < 0).sum()),
    }
    if differences:
        result["allowed_setting_differences"] = {k: {"a": va, "b": vb} for k, (va, vb) in differences.items()}
    if warnings:
        result["warnings"] = warnings
    if threshold_se is not None:
        result["threshold_se"] = threshold_se
        result["verdict"] = "PASS" if diff > threshold_se * se else "FAIL"
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", help="baseline per-episode file")
    parser.add_argument("b", help="per-episode file compared against it")
    parser.add_argument("--out", help="also write the JSON here; never overwritten")
    parser.add_argument("--threshold-se", type=float, metavar="X", help="add PASS if mean(B - A) > X standard errors")
    parser.add_argument("--score-key", help=f"row field to compare (default: {' then '.join(_SCORE_KEYS)})")
    parser.add_argument(
        "--allow-different",
        action="append",
        default=[],
        metavar="SETTING",
        help="compare although this setting differs, e.g. fn_subset for two action sets (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.threshold_se is not None and not args.threshold_se >= 0:
        parser.error("--threshold-se must be >= 0")

    try:
        result = compare(
            load_episodes(args.a, args.score_key),
            load_episodes(args.b, args.score_key),
            args.threshold_se,
            tuple(args.allow_different),
        )
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out:
            try:
                with open(args.out, "x", encoding="utf-8") as f:
                    f.write(text)
            except OSError as exc:
                raise CompareError(f"Cannot write --out (an existing file is never overwritten): {exc}") from exc
    except CompareError as exc:
        print(f"compare_eval: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    print(text, end="")
    if result.get("verdict") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
