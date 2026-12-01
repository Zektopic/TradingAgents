"""In-process caches for the data layer, safe under concurrent tool calls.

A run issues its tool calls side by side: four analysts at once, and an analyst's
own calls in parallel (eight indicators for one symbol, three statements for one
filer). Without these helpers each call reread and reparsed the same cache file,
and on a cold cache each one downloaded the same file on its own.

- :func:`single_flight` lets one caller per key do the work while the others
  with the same key wait for it, then read what it wrote.
- :class:`FileMemo` keeps a parsed file in memory until the file changes on disk.
- :class:`TTLMemo` keeps a network answer for a short time.

Every memo registers itself, so :func:`clear_all` empties them all (the test
suite calls it between tests).
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from typing import Any

_registry: list[Any] = []
_registry_lock = threading.Lock()


def _register(memo):
    with _registry_lock:
        _registry.append(memo)
    return memo


def clear_all() -> None:
    """Empty every memo in the process."""
    with _registry_lock:
        memos = list(_registry)
    for memo in memos:
        memo.clear()


class _KeyedLocks:
    """One lock per key, dropped once nobody holds or waits for it."""

    def __init__(self):
        self._guard = threading.Lock()
        self._locks: dict[Hashable, list] = {}   # key -> [lock, users]

    @contextmanager
    def hold(self, key: Hashable) -> Iterator[None]:
        with self._guard:
            entry = self._locks.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._guard:
                entry[1] -= 1
                if entry[1] == 0:
                    self._locks.pop(key, None)


_flights = _KeyedLocks()


@contextmanager
def single_flight(key: Hashable) -> Iterator[None]:
    """Run the block for one caller per ``key`` at a time, in this process.

    Wrap a check-then-fetch: the first caller fetches and writes the cache, and
    the callers that waited find it written and fetch nothing.
    """
    with _flights.hold(key):
        yield


def file_stamp(path) -> tuple | None:
    """What changes whenever the file at ``path`` does, or None if it is missing.

    The inode changes on an atomic replace, and the change time on any write or
    ``utime``, so a rewrite that keeps the size and is stamped back to the same
    mtime still reads as a change.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


class FileMemo:
    """Parsed files kept in memory until they change on disk (LRU-bounded)."""

    def __init__(self, maxsize: int = 32):
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[tuple, Any]] = OrderedDict()
        _register(self)

    def get(self, path, parse: Callable[[str], Any]) -> Any:
        """``parse(path)``, reused while the file's stamp is unchanged."""
        key = os.fspath(path)
        stamp = file_stamp(key)
        if stamp is not None:
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None and hit[0] == stamp:
                    self._entries.move_to_end(key)
                    return hit[1]
        value = parse(key)
        # Stamp again after the read: a file replaced mid-read is not kept
        # under the old stamp.
        if stamp is not None and file_stamp(key) == stamp:
            self.put(key, stamp, value)
        return value

    def put(self, path, stamp: tuple | None, value: Any) -> None:
        """Keep ``value`` as the parse of ``path`` at ``stamp``."""
        if stamp is None:
            return
        with self._lock:
            self._entries[os.fspath(path)] = (stamp, value)
            self._entries.move_to_end(os.fspath(path))
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class TTLMemo:
    """Values kept for ``ttl`` seconds (LRU-bounded). Only what is put is kept:
    a caller decides which answers are worth keeping (never a failure)."""

    def __init__(self, ttl: float, maxsize: int = 256):
        self.ttl = ttl
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        _register(self)

    _MISSING = object()

    def get(self, key: Hashable, default=None):
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return default
            if time.monotonic() - hit[0] > self.ttl:
                del self._entries[key]
                return default
            self._entries.move_to_end(key)
            return hit[1]

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._entries[key] = (time.monotonic(), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def get_or_fetch(self, key: Hashable, fetch: Callable[[], Any],
                     keep: Callable[[Any], bool] = bool) -> Any:
        """The kept value for ``key``, else ``fetch()``, kept when ``keep(value)``.

        Concurrent callers for one key fetch once: the others wait and read it.
        """
        value = self.get(key, self._MISSING)
        if value is not self._MISSING:
            return value
        with single_flight((id(self), key)):
            value = self.get(key, self._MISSING)
            if value is not self._MISSING:
                return value
            value = fetch()
            if keep(value):
                self.put(key, value)
            return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
