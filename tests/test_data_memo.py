"""The data layer's in-process caches: one fetch per key under concurrency, and
a parsed file reused only while the file is unchanged."""

from __future__ import annotations

import os
import threading
import time

import pytest

from tradingagents.dataflows import memo


@pytest.mark.unit
def test_single_flight_runs_one_caller_per_key_at_a_time():
    inside, most, lock = 0, 0, threading.Lock()

    def work():
        nonlocal inside, most
        with memo.single_flight("k"):
            with lock:
                inside += 1
                most = max(most, inside)
            time.sleep(0.01)
            with lock:
                inside -= 1

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1


@pytest.mark.unit
def test_single_flight_does_not_hold_other_keys():
    done = threading.Event()

    def other_key():
        with memo.single_flight("b"):
            done.set()

    with memo.single_flight("a"):
        t = threading.Thread(target=other_key)
        t.start()
        t.join(timeout=2)
        assert done.is_set(), "a different key waited on a held one"


@pytest.mark.unit
def test_file_memo_parses_once_until_the_file_changes(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("one")
    parses = []
    cache = memo.FileMemo()

    def parse(p):
        parses.append(p)
        return open(p).read()

    assert cache.get(path, parse) == "one"
    assert cache.get(path, parse) == "one"
    assert len(parses) == 1

    # Same size, stamped back to the same mtime: the change time still moves.
    stat = os.stat(path)
    path.write_text("two")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert cache.get(path, parse) == "two"
    assert len(parses) == 2


@pytest.mark.unit
def test_file_memo_rereads_a_missing_file_each_time(tmp_path):
    cache = memo.FileMemo()
    calls = []
    for _ in range(2):
        cache.get(tmp_path / "missing", lambda p: calls.append(p))
    assert len(calls) == 2


@pytest.mark.unit
def test_file_memo_is_bounded(tmp_path):
    cache = memo.FileMemo(maxsize=2)
    for name in "abc":
        (tmp_path / name).write_text(name)
        cache.get(tmp_path / name, lambda p: p)
    assert len(cache._entries) == 2


@pytest.mark.unit
def test_ttl_memo_keeps_only_what_passes_keep_and_expires():
    cache = memo.TTLMemo(ttl=0.05)
    calls = []

    def fetch():
        calls.append(1)
        return {} if len(calls) == 1 else {"name": "x"}

    assert cache.get_or_fetch("k", fetch) == {}          # empty: not kept
    assert cache.get_or_fetch("k", fetch) == {"name": "x"}
    assert cache.get_or_fetch("k", fetch) == {"name": "x"}
    assert len(calls) == 2
    time.sleep(0.06)
    cache.get_or_fetch("k", fetch)
    assert len(calls) == 3


@pytest.mark.unit
def test_ttl_memo_fetches_once_for_concurrent_callers():
    cache = memo.TTLMemo(ttl=60)
    calls = []

    def fetch():
        calls.append(1)
        time.sleep(0.02)
        return "value"

    threads = [threading.Thread(target=cache.get_or_fetch, args=("k", fetch)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1


@pytest.mark.unit
def test_a_failed_fetch_is_not_kept():
    cache = memo.TTLMemo(ttl=60)

    def boom():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        cache.get_or_fetch("k", boom)
    assert cache.get_or_fetch("k", lambda: "up") == "up"


@pytest.mark.unit
def test_clear_all_empties_every_memo(tmp_path):
    ttl = memo.TTLMemo(ttl=60)
    ttl.put("k", 1)
    files = memo.FileMemo()
    (tmp_path / "f").write_text("x")
    files.get(tmp_path / "f", lambda p: 1)
    memo.clear_all()
    assert ttl.get("k") is None and not files._entries
