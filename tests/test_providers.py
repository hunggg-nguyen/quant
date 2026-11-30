import io
import zipfile
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest

from lab.data.cache import BarCache
from lab.data.lake import Lake
from lab.data.provider import ProviderError
from lab.data.providers.extra import (
    CoinbaseCandles,
    Edgar,
    FallbackProvider,
    FamaFrench,
    Fred,
    Stooq,
    cross_check,
    dedupe_news,
    parse_rss,
)
from lab.data.quality import calendar_gaps


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_stooq_parse_and_symbol_map():
    csv = "Date,Open,High,Low,Close,Volume\n2024-01-02,1,2,0.5,1.5,100\n2024-01-03,1.5,2,1,1.8,200\n"
    s = Stooq(client(lambda r: httpx.Response(200, text=csv)))
    df = s.bars("SPY", date(2024, 1, 1), date(2024, 1, 5))
    assert list(df.columns) == ["open", "high", "low", "close", "adj_close", "volume"] and len(df) == 2
    assert Stooq.map_symbol("SPY") == "spy.us" and Stooq.map_symbol("EURUSD=X") == "eurusd"
    assert Stooq.map_symbol("BTC-USD") == "btc.v" and Stooq.map_symbol("^SPX") == "^spx"
    with pytest.raises(ProviderError):
        Stooq(client(lambda r: httpx.Response(200, text="No data"))).bars("X", date(2024, 1, 1), date(2024, 1, 2))


def test_fallback_and_cross_check():
    class Bad:
        name = "bad"

        def bars(self, *a):
            raise ProviderError("down")

    class Good:
        name = "good"

        def bars(self, *a):
            return pd.DataFrame({"close": [1.0]})
    fb = FallbackProvider([Bad(), Good()])
    assert len(fb.bars("X", date(2024, 1, 1), date(2024, 1, 2))) == 1 and fb.used == "good"
    with pytest.raises(ProviderError, match="all providers failed"):
        FallbackProvider([Bad()]).bars("X", date(2024, 1, 1), date(2024, 1, 2))
    a, b = pd.Series([100, 101, 102.0]), pd.Series([100, 101.0, 105])
    assert len(cross_check(a, b)) == 1


def test_fred_nan_dots_vintage_and_missing_key():
    seen = {}

    def h(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"observations": [
            {"date": "2024-01-02", "value": "4.1", "realtime_start": "a", "realtime_end": "b"},
            {"date": "2024-01-03", "value": ".", "realtime_start": "a", "realtime_end": "b"}]})
    f = Fred(client(h), key="K")
    df = f.series("DGS10", date(2024, 1, 1), date(2024, 1, 5), vintage=date(2024, 1, 4))
    assert df["value"].isna().sum() == 1 and seen["realtime_start"] == "2024-01-04"
    with pytest.raises(ProviderError, match="FRED_API_KEY"):
        Fred(client(h), key="").series("X", date(2024, 1, 1), date(2024, 1, 2))


def test_french_parse_sentinel_and_percent():
    body = ("junk header\n\n,Mkt-RF,SMB,HML,RF\n20240102,1.0,0.5,-0.2,0.01\n20240103,-99.99,0.1,0.1,0.01\n\n"
            "Annual footer\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("f.csv", body)
    df = FamaFrench.parse(buf.getvalue())
    assert len(df) == 2 and df["Mkt-RF"].iloc[0] == pytest.approx(0.01) and np.isnan(df["Mkt-RF"].iloc[1])


def test_edgar_requires_ua_and_parses(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(ProviderError, match="SEC_USER_AGENT"):
        Edgar()

    def h(req):
        if "company_tickers" in str(req.url):
            return httpx.Response(200, json={"0": {"ticker": "AAPL", "cik_str": 320193}})
        assert req.headers["user-agent"] == "T t@t"
        return httpx.Response(200, json={"filings": {"recent": {
            "form": ["8-K", "10-K"], "filingDate": ["2024-01-01", "2023-11-01"],
            "accessionNumber": ["0001-24-000001", "0001-23-000002"], "primaryDocument": ["a.htm", "b.htm"]}}})
    out = Edgar(client(h), "T t@t").filings("aapl", forms=("10-K",))
    assert len(out) == 1 and out[0].url.endswith("/000123000002/b.htm")


def test_rss_parse_and_dedupe():
    xml = ("<rss><channel><item><title>Apple soars</title><link>http://a/1</link>"
           "<pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate></item>"
           "<item><title>APPLE SOARS!</title><link>http://b/2</link><pubDate>Mon, 01 Jan 2024 11:00:00 GMT</pubDate></item>"
           "<item><title></title><link>http://c</link></item></channel></rss>")
    items = parse_rss(xml, "t")
    assert len(items) == 2 and len(dedupe_news(items)) == 1


class Fake:
    name = "fake"

    def __init__(self, factor=1.0):
        self.factor, self.calls = factor, []

    def bars(self, symbol, start, end):
        self.calls.append(start)
        idx = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
        c = pd.Series(np.linspace(100, 110, 60), index=idx)
        d = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": c * self.factor,
                          "volume": 1.0})
        return d[d.index.date >= start]


def test_cache_refetches_all_history_on_corporate_action(tmp_path):
    c = BarCache(tmp_path / "t.duckdb")
    p = Fake(1.0)
    c.get(p, "X", date(2024, 1, 1), date(2024, 3, 1))
    p.factor = 0.5                                       # e.g. split restated adjusted history
    out = c.get(p, "X", date(2024, 1, 1), date(2024, 3, 1))
    assert out["adj_close"].iloc[0] == pytest.approx(50.0)        # old rows replaced, not mixed
    assert p.calls[-1] == date(2024, 1, 1)


def test_calendar_gaps_and_lake_atomic(tmp_path):
    idx = pd.bdate_range("2024-01-02", "2024-03-29", tz="UTC")
    full = pd.DataFrame({"close": 1.0}, index=idx)
    holes = full.drop(full.index[10:20])
    assert any(i.code == "MISSING_SESSIONS" for i in calendar_gaps(holes, "X"))
    assert calendar_gaps(full.drop(pd.Timestamp("2024-01-15", tz="UTC")), "X") == []   # MLK holiday
    lake = Lake(tmp_path)
    df = pd.DataFrame({"recv_ts": [1.7e9, 1.7e9 + 86400 * 2], "price": [1.0, 2.0]})
    files = lake.write("ticks", df)
    assert len(files) == 2 and not list(tmp_path.rglob("*.tmp"))
    assert lake.read("ticks", "price > 1.5")["price"].tolist() == [2.0]
    assert lake.read("nothing").empty


def test_coinbase_candles_and_stooq_challenge():
    rows = [[1704153600, 40000, 42000, 41000, 41500, 10.0], [1704067200, 39000, 41000, 40000, 40500, 12.0]]
    df = CoinbaseCandles(client(lambda r: httpx.Response(200, json=rows))).bars(
        "BTC-USD", date(2024, 1, 1), date(2024, 1, 3))
    assert df.index.is_monotonic_increasing and df.close.iloc[0] == 40500
    with pytest.raises(ProviderError):
        CoinbaseCandles(client(lambda r: httpx.Response(200, json=[]))).bars("SPY", date(2024, 1, 1), date(2024, 1, 2))
    with pytest.raises(ProviderError, match="anti-bot"):
        Stooq(client(lambda r: httpx.Response(200, text="<!DOCTYPE html><html>js check"))).bars(
            "X", date(2024, 1, 1), date(2024, 1, 2))
