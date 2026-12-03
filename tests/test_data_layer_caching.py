"""The data tools share work under concurrency: one download per file, one parse
per file version, and Yahoo answers reused for a few minutes. What they return
is unchanged."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from stockstats import wrap

from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.vendors import sec_edgar
from tradingagents.dataflows.vendors.yahoo import fundamentals, market, ohlcv

# A past day: the file a download writes is stamped with the real clock, and the
# cache serves a past date from a file written today.
AS_OF = (pd.Timestamp.today().normalize() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
EARLIER = (pd.Timestamp(AS_OF) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")


def _bars(days=300, end=AS_OF):
    dates = pd.bdate_range(end=end, periods=days)
    close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, days))
    return pd.DataFrame({"Date": dates, "Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": np.full(days, 1e6)}).set_index("Date")


def _patch_ohlcv(monkeypatch, tmp_path, download):
    monkeypatch.setattr(ohlcv, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    monkeypatch.setattr(ohlcv.yf, "Ticker", lambda symbol: SimpleNamespace(history=download))


def _run_together(n, target):
    results, barrier = [None] * n, threading.Barrier(n)

    def call(i):
        barrier.wait()
        results[i] = target()

    threads = [threading.Thread(target=call, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# --- OHLCV --------------------------------------------------------------------

@pytest.mark.unit
def test_parallel_calls_on_a_cold_cache_download_once(tmp_path, monkeypatch):
    downloads = []

    def download(*a, **k):
        downloads.append(1)
        time.sleep(0.05)   # long enough for every caller to arrive
        return _bars()

    _patch_ohlcv(monkeypatch, tmp_path, download)
    frames = _run_together(8, lambda: ohlcv.load_ohlcv("AAPL", AS_OF))

    assert len(downloads) == 1
    assert all(frame["Close"].tolist() == frames[0]["Close"].tolist() for frame in frames)


@pytest.mark.unit
def test_a_cached_file_is_parsed_once_per_version(tmp_path, monkeypatch):
    _patch_ohlcv(monkeypatch, tmp_path, lambda *a, **k: _bars())
    ohlcv.load_ohlcv("AAPL", AS_OF)   # downloads and writes the file

    reads = []
    real_read_csv = pd.read_csv
    monkeypatch.setattr(ohlcv.pd, "read_csv", lambda *a, **k: reads.append(1) or real_read_csv(*a, **k))
    monkeypatch.setattr(ohlcv.yf, "Ticker", lambda symbol: pytest.fail("a fresh cache was refetched"))
    for as_of in (AS_OF, EARLIER, AS_OF):
        ohlcv.load_ohlcv("AAPL", as_of)
    assert len(reads) == 1


@pytest.mark.unit
def test_a_caller_changing_its_frame_does_not_change_the_next_callers(tmp_path, monkeypatch):
    _patch_ohlcv(monkeypatch, tmp_path, lambda *a, **k: _bars())
    ohlcv.load_ohlcv("AAPL", AS_OF)
    first = ohlcv.load_ohlcv("AAPL", AS_OF)
    expected = first["Close"].tolist()
    first.loc[:, "Close"] = -1.0
    assert ohlcv.load_ohlcv("AAPL", AS_OF)["Close"].tolist() == expected


@pytest.mark.unit
def test_a_shared_frame_still_filters_to_each_callers_date(tmp_path, monkeypatch):
    _patch_ohlcv(monkeypatch, tmp_path, lambda *a, **k: _bars())
    ohlcv.load_ohlcv("AAPL", AS_OF)
    monkeypatch.setattr(ohlcv.yf, "Ticker", lambda symbol: pytest.fail("a fresh cache was refetched"))
    bars = _bars().index
    assert ohlcv.load_ohlcv("AAPL", EARLIER)["Date"].max() == bars[bars <= EARLIER].max()
    assert ohlcv.load_ohlcv("AAPL", AS_OF)["Date"].max() == bars.max()


# --- indicators -----------------------------------------------------------------

def _reference_bulk(data, indicator):
    """The row-by-row reading the vectorized one replaced."""
    df = wrap(data.copy())
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df[indicator]
    out = {}
    for _, row in df.iterrows():
        out[row["Date"]] = "N/A" if pd.isna(row[indicator]) else str(row[indicator])
    return out


def _reference_window(values, as_of, look_back_days):
    day, before, text = datetime.strptime(as_of, "%Y-%m-%d"), None, ""
    before = day - timedelta(days=look_back_days)
    while day >= before:
        key = day.strftime("%Y-%m-%d")
        text += f"{key}: {values.get(key, 'N/A: Not a trading day (weekend or holiday)')}\n"
        day -= timedelta(days=1)
    return text


@pytest.mark.unit
@pytest.mark.parametrize("indicator", ["close_50_sma", "close_200_sma", "close_10_ema", "macd", "macds",
                                       "macdh", "rsi", "boll", "boll_ub", "boll_lb", "atr", "vwma", "mfi"])
def test_indicator_output_matches_the_row_by_row_reading(monkeypatch, indicator):
    data = _bars(days=400, end="2026-07-17").reset_index()
    data.loc[50, "Close"] = np.nan   # a gap, as stockstats sees it
    monkeypatch.setattr(market, "load_ohlcv", lambda symbol, as_of: data[data["Date"] <= as_of].copy())

    for as_of, look_back in (("2026-07-17", 30), ("2026-07-12", 7), ("2026-03-02", 0)):
        expected_values = _reference_bulk(data[data["Date"] <= as_of], indicator)
        assert market._get_stock_stats_bulk("X", indicator, as_of) == expected_values
        text = market.get_stock_stats_indicators_window("X", indicator, as_of, look_back)
        assert _reference_window(expected_values, as_of, look_back) in text


# --- SEC EDGAR ------------------------------------------------------------------

@pytest.fixture
def sec_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    return tmp_path


@pytest.mark.unit
def test_parallel_statement_calls_fetch_a_filer_once(sec_cache, monkeypatch):
    fetches = []

    def fetch(url):
        fetches.append(url)
        time.sleep(0.05)
        return {"facts": {"us-gaap": {}}}

    monkeypatch.setattr(sec_edgar, "_fetch_json", fetch)
    results = _run_together(3, lambda: sec_edgar._cached_json("https://x/CIK1.json", "CIK1.json"))
    assert len(fetches) == 1
    assert all(r == {"facts": {"us-gaap": {}}} for r in results)


@pytest.mark.unit
def test_a_cached_filing_history_is_parsed_once(sec_cache, monkeypatch):
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: {"facts": {}})
    sec_edgar._cached_json("https://x/CIK1.json", "CIK1.json")
    from tradingagents.dataflows import memo

    memo.clear_all()   # as in a new process: only the file is left
    parses = []
    real = sec_edgar._read_json
    monkeypatch.setattr(sec_edgar, "_read_json", lambda path: parses.append(path) or real(path))
    monkeypatch.setattr(sec_edgar, "_fetch_json", lambda url: pytest.fail("a fresh file was refetched"))
    for _ in range(3):
        sec_edgar._cached_json("https://x/CIK1.json", "CIK1.json")
    assert len(parses) == 1


@pytest.mark.unit
def test_cik_lookup_matches_a_scan_of_the_table(monkeypatch):
    table = {"0": {"ticker": "AAPL", "cik_str": 320193},
             "1": {"ticker": "aapl", "cik_str": 999},          # a later listing loses
             "2": {"ticker": "MSFT", "cik_str": 789019}}
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda url, name: table)
    assert sec_edgar.cik_for(" aapl ") == "0000320193"
    assert sec_edgar.cik_for("MSFT") == "0000789019"
    assert sec_edgar.cik_for("NOPE") is None

    renewed = {"0": {"ticker": "AAPL", "cik_str": 1}}
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda url, name: renewed)
    assert sec_edgar.cik_for("AAPL") == "0000000001", "a new ticker map was not reindexed"


# --- Yahoo answers ---------------------------------------------------------------

class _FakeTicker:
    info_reads: list = []
    infos: list = []

    def __init__(self, symbol):
        self.symbol = symbol

    @property
    def info(self):
        _FakeTicker.info_reads.append(self.symbol)
        return _FakeTicker.infos.pop(0) if len(_FakeTicker.infos) > 1 else _FakeTicker.infos[0]


@pytest.fixture
def fake_yahoo(monkeypatch):
    _FakeTicker.info_reads = []
    _FakeTicker.infos = [{"longName": "Apple Inc.", "sector": "Technology", "currency": "USD",
                          "marketCap": 3_000_000_000_000}]
    monkeypatch.setattr(fundamentals.yf, "Ticker", _FakeTicker)
    return _FakeTicker


@pytest.mark.unit
def test_identity_and_fundamentals_share_one_profile_fetch(fake_yahoo):
    profile = fundamentals.get_company_profile("AAPL")
    report = fundamentals.get_fundamentals("AAPL", get_current_date())
    assert profile["longName"] == "Apple Inc."
    assert "Apple Inc." in report
    assert fake_yahoo.info_reads == ["AAPL"]


@pytest.mark.unit
def test_an_empty_profile_is_asked_for_again(fake_yahoo):
    fake_yahoo.infos = [{}, {"longName": "Apple Inc."}]
    assert fundamentals.get_company_profile("AAPL") == {}
    assert fundamentals.get_company_profile("AAPL") == {"longName": "Apple Inc."}
    assert len(fake_yahoo.info_reads) == 2


@pytest.mark.unit
def test_a_caller_cannot_change_the_kept_profile(fake_yahoo):
    fundamentals.get_company_profile("AAPL")["longName"] = "changed"
    assert fundamentals.get_company_profile("AAPL")["longName"] == "Apple Inc."


# --- closes for settlement ---------------------------------------------------------

@pytest.mark.unit
def test_closes_of_a_settled_window_are_fetched_once(monkeypatch):
    fetches = []

    def history(start, end):
        fetches.append((start, end))
        return pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2026-01-05", "2026-01-06"]))

    monkeypatch.setattr(market.yf, "Ticker", lambda symbol: SimpleNamespace(history=history))
    for _ in range(3):
        closes = market.get_closes("SPY", "2026-01-01", "2026-01-20")
    assert closes.tolist() == [1.0, 2.0]
    assert len(fetches) == 1

    today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    for _ in range(2):
        market.get_closes("SPY", "2026-01-01", today)
    assert len(fetches) == 3, "a window still trading must be fetched every time"
