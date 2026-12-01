"""What the data cache holds on disk, and clearing it.

The cache keeps one price history per symbol and one SEC EDGAR filing history
per filer, and nothing ever prunes it: a filer's history runs to tens of
megabytes, so a cache that has seen many tickers grows without bound. Saved
checkpoints live under the same directory but are resume state, not cache, so
clearing leaves them unless asked.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path

from tradingagents.dataflows import memo


@dataclass
class CacheGroup:
    name: str
    description: str
    files: list[Path]

    @property
    def size(self) -> int:
        total = 0
        for path in self.files:
            with contextlib.suppress(OSError):   # removed meanwhile
                total += path.stat().st_size
        return total


def _files(paths) -> list[Path]:
    return sorted(path for path in paths if path.is_file())


def cache_groups(cache_dir) -> list[CacheGroup]:
    """The cache's contents by kind. Files the cache did not write are not listed."""
    root = Path(cache_dir)
    if not root.is_dir():
        return [CacheGroup("prices", "price history, one file per symbol", []),
                CacheGroup("sec_edgar", "SEC EDGAR ticker map and filing histories", []),
                CacheGroup("partial", "unfinished writes left by an interrupted run", []),
                CacheGroup("checkpoints", "saved run state for --checkpoint resume", [])]
    return [
        CacheGroup("prices", "price history, one file per symbol", _files(root.glob("*-YFin-data.csv"))),
        CacheGroup("sec_edgar", "SEC EDGAR ticker map and filing histories",
                   _files((root / "sec_edgar").glob("*.json"))),
        CacheGroup("partial", "unfinished writes left by an interrupted run",
                   _files([*root.glob("*.tmp"), *(root / "sec_edgar").glob("*.tmp")])),
        CacheGroup("checkpoints", "saved run state for --checkpoint resume",
                   _files((root / "checkpoints").glob("*.db*"))),
    ]


def clear_cache(cache_dir, checkpoints: bool = False) -> tuple[int, int]:
    """Delete the cached data (and the checkpoints too when asked).

    Returns (files deleted, bytes freed). A file in use elsewhere is left; the
    next run that needs it refetches or rewrites it.
    """
    removed = freed = 0
    for group in cache_groups(cache_dir):
        if group.name == "checkpoints" and not checkpoints:
            continue
        for path in group.files:
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError:
                continue
            removed += 1
            freed += size
    memo.clear_all()
    return removed, freed


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"
