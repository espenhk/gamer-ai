"""Episode metadata, car selection and the red-to-green gradient.

Shared by the two mega-replay stages (``ghost_batch`` and ``mega_replay``).
"""

import colorsys
import json
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

logger = logging.getLogger(__name__)

MANIFEST_NAMES = ("ghosts_manifest.json", "manifest.json", "episodes.json")
SELECT_MODES = ("evenly", "improvements")


@dataclass(frozen=True)
class Episode:
    """One training episode and the file (input script or replay) that holds its run."""

    episode: int
    path: Path
    reward: float | None = None
    improved: bool | None = None
    finished: bool | None = None
    time_ms: int | None = None  # ghost race time, or the script's end time


def load_manifest(path: Path) -> dict[str, dict]:
    """Read a manifest (``{"episodes": [...]}``, a list, or JSON lines) keyed by file name."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("episodes", [data])
    entries = {}
    for entry in data:
        for key in ("file", "script"):
            if entry.get(key):
                entries[Path(entry[key]).name] = entry
    return entries


def find_manifest(*directories: Path) -> Path | None:
    for directory in directories:
        for name in MANIFEST_NAMES:
            if (directory / name).is_file():
                return directory / name
    return None


def _natural_key(path: Path) -> list:
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def collect_episodes(files: list[Path], manifest: dict[str, dict]) -> list[Episode]:
    """Attach an episode number and metadata to each file, in training order.

    The number comes from the manifest, else the last integer in the file name.
    When any file has neither, or numbers repeat, natural file-name order is used.
    """
    files = sorted(files, key=_natural_key)
    numbers = []
    for f in files:
        number = manifest.get(f.name, {}).get("episode")
        if number is None:
            found = re.findall(r"\d+", f.name.split(".")[0])
            number = int(found[-1]) if found else None
        numbers.append(number)
    if None in numbers or len(set(numbers)) != len(numbers):
        logger.warning("Episode numbers missing or repeated; using file-name order as training order.")
        numbers = list(range(1, len(files) + 1))
    episodes = [
        Episode(
            episode=int(n),
            path=f,
            reward=manifest.get(f.name, {}).get("reward"),
            improved=manifest.get(f.name, {}).get("improved"),
            finished=manifest.get(f.name, {}).get("finished"),
            time_ms=manifest.get(f.name, {}).get("end_time_ms"),
        )
        for f, n in zip(files, numbers, strict=True)
    ]
    return sorted(episodes, key=lambda e: e.episode)


def _improvements(episodes: list[Episode]) -> list[Episode]:
    """Episodes that beat everything before them (manifest flag, else reward, else race time)."""
    if any(e.improved is not None for e in episodes):
        return [e for e in episodes if e.improved]
    by_reward = any(e.reward is not None for e in episodes)
    best = None
    kept = []
    for e in episodes:
        if by_reward:
            score = e.reward
        else:
            score = None if e.time_ms is None or e.finished is False else -e.time_ms
        if score is not None and (best is None or score > best):
            best = score
            kept.append(e)
    return kept


def select_episodes(episodes: list[Episode], cars: int, mode: str = "evenly") -> list[Episode]:
    """Pick at most *cars* episodes (0 = no limit), always keeping the first and last."""
    if mode not in SELECT_MODES:
        raise ValueError(f"unknown selection mode {mode!r}")
    pool = _improvements(episodes) if mode == "improvements" else list(episodes)
    if cars <= 0 or len(pool) <= cars:
        return pool
    if cars == 1:
        return [pool[-1]]
    return [pool[round(i * (len(pool) - 1) / (cars - 1))] for i in range(cars)]


def gradient_colour(episode: int, first: int, last: int, levels: int) -> tuple[int, int, int]:
    """RGB for *episode*, hue running from red (*first*) to green (*last*) in *levels* steps."""
    t = 1.0 if last <= first else (episode - first) / (last - first)
    t = min(1.0, max(0.0, t))
    if levels > 1:
        t = round(t * (levels - 1)) / (levels - 1)
    r, g, b = colorsys.hsv_to_rgb(t / 3.0, 1.0, 1.0)
    return round(r * 255), round(g * 255), round(b * 255)


def with_time(episode: Episode, time_ms: int | None) -> Episode:
    """Fill in the race time when the manifest had none."""
    return episode if episode.time_ms is not None else replace(episode, time_ms=time_ms)
