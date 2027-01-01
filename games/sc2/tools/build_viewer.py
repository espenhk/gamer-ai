"""Build a self-contained HTML viewer from one or two SC2 episode recordings.

Usage::

    python -m games.sc2.tools.build_viewer a.json.gz [b.json.gz] --out viewer.html [--fragment]

Two recordings are shown side by side (stacked on a phone) on the seeds both
hold, with one scrubber.  The file needs no network: script, style and data are
inside it.  ``--fragment`` writes only the block to embed in another page.
Equal input gives a byte-identical file.
"""

from __future__ import annotations

import argparse
import html
import logging
import math
from pathlib import Path

from games.sc2.tools.recording import SIDES, dumps, read_recording

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("viewer.tpl.html")
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_TOP = len(_ALPHABET) - 1
_MIN_VIEW = 16  # pixels; a few units close together are not blown up further

_FIELD = (
    '<div class="field">'
    '<div class="row"><span class="name"></span><span class="score"></span></div>'
    '<div class="row small"><span class="order"></span><span class="count" title="own units vs enemies"></span></div>'
    '<canvas class="map" role="img"></canvas>'
    '<div class="strip" role="slider" tabindex="0" aria-label="Orders over the episode. Tap or use arrow keys to seek.">'
    '<canvas aria-hidden="true"></canvas></div>'
    "</div>"
)

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>body{{margin:0;padding:6px 8px;background:#fff;color-scheme:light dark}}
@media (prefers-color-scheme:dark){{body{{background:#15171a}}}}</style>
</head>
<body>
{body}</body>
</html>
"""


def _shared_seeds(recordings: list[dict]) -> list[int]:
    seeds = [e["seed"] for e in recordings[0]["episodes"]]
    for other in recordings[1:]:
        theirs = {e["seed"] for e in other["episodes"]}
        dropped = sorted(set(seeds) ^ theirs)
        if dropped:
            logger.warning("seeds in only one recording are left out: %s", ", ".join(map(str, dropped)))
        seeds = [s for s in seeds if s in theirs]
    if not seeds:
        raise ValueError("the recordings have no seed in common")
    return seeds


def _compare(recordings: list[dict]) -> list[str]:
    """Names of settings that differ; raises if the seeds mean different episodes."""
    first, *rest = recordings
    differing: set[str] = set()
    for other in rest:
        if other["map_name"] != first["map_name"]:
            raise ValueError(f"different maps: {first['map_name']} and {other['map_name']}")
        a, b = first["settings"], other["settings"]
        differing.update(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    fatal = differing & {"episode_seeding", "screen_size"}
    if fatal:
        raise ValueError(f"the recordings differ in {', '.join(sorted(fatal))}: one seed is not one episode")
    if differing:
        logger.warning("the recordings differ in %s", ", ".join(sorted(differing)))
    return sorted(differing)


def viewer_data(recordings: list[dict], labels: list[str] | None = None) -> dict:
    """The compact structure the template draws, from loaded recordings."""
    differing = _compare(recordings)
    seeds = _shared_seeds(recordings)
    episodes = [{e["seed"]: e for e in r["episodes"]} for r in recordings]
    used = [by_seed[s] for by_seed in episodes for s in seeds]

    names: dict[str, str] = {}
    functions: dict[str, str] = {}
    for recording in recordings:
        names.update(recording["unit_types"])
        functions.update(recording["functions"])

    # Extent, highest health per kind and the kinds, over what is shown.
    xs: list[int] = []
    ys: list[int] = []
    health: dict[tuple[int, int], int] = {}
    for episode in used:
        for frame in episode["frames"]:
            for side, name in enumerate(SIDES):
                for kind, x, y, hp in frame[name]:
                    xs.append(x)
                    ys.append(y)
                    health[side, kind] = max(hp, health.get((side, kind), 1))
            if frame.get("target"):
                xs.append(frame["target"][0])
                ys.append(frame["target"][1])
    x0, y0, width, height = _view(xs, ys)
    scale = max(1, math.ceil(max(width, height) / _TOP))
    kinds = sorted(health)[: len(_ALPHABET)]
    index = {key: i for i, key in enumerate(kinds)}

    def _char(value: float) -> str:
        return _ALPHABET[min(_TOP, max(0, int(round(value))))]

    def _units(frame: dict) -> str:
        out = []
        # Own units last, so they are drawn on top.
        for side in (2, 1, 0):
            for kind, x, y, hp in frame[SIDES[side]]:
                key = (side, kind)
                if key in index:
                    out.append(
                        _ALPHABET[index[key]]
                        + _char((x - x0) / scale)
                        + _char((y - y0) / scale)
                        + _char(hp / health[key] * _TOP)
                    )
        return "".join(out)

    def _totals(frame: dict) -> list[int]:
        return [v for side in ("own", "enemy") for v in (len(frame[side]), sum(u[3] for u in frame[side]))]

    def _order(frame: dict) -> list | int:
        if "action" not in frame:
            return 0
        tx, ty = frame["target"] or (None, None)
        return [frame["action"], frame["sent"], frame["deferred"], tx, ty]

    def _episode(episode: dict) -> dict:
        frames = episode["frames"]
        return {
            "score": episode["score"],
            "cut": int(episode["truncated"]),
            "u": [_units(f) for f in frames],
            "s": [f["score"] for f in frames],
            "h": [_totals(f) for f in frames],
            "o": [_order(f) for f in frames],
        }

    policies = [r["label"] for r in recordings]
    for i, label in enumerate((labels or [])[: len(policies)]):
        policies[i] = label
    about = [f"Map {recordings[0]['map_name']}."]
    about += [
        f"{label}: {r['policy_type']}, {r['model']} weights {r['policy_sha256'][:12]}, code {r['code_version']}."
        for label, r in zip(policies, recordings)
    ]
    if differing:
        about.append(f"The runs differ in: {', '.join(differing)}.")
    dropped = sum(e["units_dropped"] for e in used)
    if dropped:
        about.append(f"Units over the recording's cap are missing from the map and the counts ({dropped} in all).")
    if len(health) > len(kinds):
        about.append(f"{len(health) - len(kinds)} unit kinds past the first {len(kinds)} are not drawn.")
    return {
        "about": " ".join(about),
        "map": recordings[0]["map_name"],
        "policies": policies,
        "warmup": [int(any(e["frames"][0].get("warmup") for e in r["episodes"])) for r in recordings],
        "view": [x0, y0, width, height],
        "scale": scale,
        "kinds": [[SIDES[side], names.get(str(kind), f"unit {kind}")] for side, kind in kinds],
        "fns": functions,
        "seeds": [{"seed": s, "ep": [_episode(by_seed[s]) for by_seed in episodes]} for s in seeds],
    }


def _view(xs: list[int], ys: list[int]) -> tuple[int, int, int, int]:
    """``(x0, y0, width, height)`` in screen pixels around everything shown."""

    def _span(values: list[int]) -> tuple[int, int]:
        if not values:
            return 0, 64
        low, high = min(values) - 2, max(values) + 3
        grow = max(0, _MIN_VIEW - (high - low))
        return low - grow // 2, high - low + grow

    x0, width = _span(xs)
    y0, height = _span(ys)
    # Keep the map between square-ish shapes that fit a phone.
    if width < height:
        x0, width = x0 - (height - width) // 2, height
    elif width > 2 * height:
        y0, height = y0 - (width // 2 - height) // 2, width // 2
    return x0, y0, width, height


def _embed(data: dict) -> str:
    """JSON that cannot end or comment out its ``<script>`` element."""
    return dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render(recordings: list[dict], labels: list[str] | None = None, *, fragment: bool = False) -> str:
    """The viewer for one or two loaded recordings, as a page or a fragment."""
    if not 1 <= len(recordings) <= 2:
        raise ValueError("give one or two recordings")
    data = viewer_data(recordings, labels)
    template = _TEMPLATE.read_text(encoding="utf-8")
    template = template.replace('<div class="sc2rp">', f'<div class="sc2rp" data-count="{len(recordings)}">', 1)
    template = template.replace("__FIELDS__", _FIELD * len(recordings), 1)
    # The data goes in last, so nothing in it is taken for a placeholder.
    head, tail = template.split("__DATA__")
    body = head + _embed(data) + tail
    if fragment:
        return body
    title = f"{data['map']}: {' vs '.join(data['policies'])}"
    return _PAGE.format(title=html.escape(title), body=body)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m games.sc2.tools.build_viewer", description=__doc__.split("\n")[0])
    parser.add_argument("recordings", nargs="+", help="one or two files from games.sc2.tools.record_episodes")
    parser.add_argument("--out", required=True, help="HTML file to write (overwritten)")
    parser.add_argument("--label", action="append", help="name for a recording; repeat in the same order")
    parser.add_argument("--fragment", action="store_true", help="write only the embeddable block, without <html>")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    if any(out.resolve() == Path(p).resolve() for p in args.recordings):
        raise SystemExit("--out is one of the recordings")
    try:
        text = render([read_recording(p) for p in args.recordings], args.label, fragment=args.fragment)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    logger.info("%s (%d bytes)", out, out.stat().st_size)


if __name__ == "__main__":
    main()
