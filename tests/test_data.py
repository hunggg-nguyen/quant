from datetime import date

import numpy as np
import pandas as pd
import pytest

from lab.data.cache import BarCache
from lab.data.quality import check_bars, has_errors
from lab.errors import InvalidSpec
from lab.portfolio.loader import load


def bars(n=60, seed=0):
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                         "adj_close": c, "volume": 1.0}, index=idx)


class Fake:
    name = "fake"

    def __init__(self):
        self.calls = []

    def bars(self, symbol, start, end):
        self.calls.append(start)
        return bars()[lambda d: d.index.date >= start]


def test_quality_clean_and_flags():
    assert check_bars(bars(), "X") == []
    d = bars()
    d.iloc[10, d.columns.get_loc("high")] = 1.0
    assert has_errors(check_bars(d, "X"))
    d = bars().tz_localize(None)
    assert any(i.code == "TZ_NAIVE" for i in check_bars(d, "X"))
    assert check_bars(pd.DataFrame(), "X")[0].code == "EMPTY"


def test_cache_incremental_and_offline(tmp_path):
    c, p = BarCache(tmp_path / "t.duckdb", overlap_days=5), Fake()
    c.get(p, "X", date(2024, 1, 1), date(2024, 3, 1))
    c.get(p, "X", date(2024, 1, 1), date(2024, 3, 1))
    assert p.calls[1] > p.calls[0]  # second call fetched only the tail
    off = c.get(None, "X", date(2024, 1, 1), date(2024, 3, 1))
    assert len(off) == 60 and off.index.is_unique


def test_loader_merges_and_rejects(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("positions:\n - {symbol: spy, qty: 1}\n - {symbol: SPY, qty: 2}\n - {symbol: X, qty: 0}\n")
    assert load(f).qty == {"SPY": 3.0}
    f.write_text("positions: []\n")
    with pytest.raises(InvalidSpec):
        load(f)


def test_cache_shared_by_concurrent_processes(tmp_path):
    """Regression: a long-lived DuckDB connection locked the file for every other process."""
    import subprocess
    import sys
    db = tmp_path / "shared.duckdb"
    c = BarCache(db)
    c.get(Fake(), "X", date(2024, 1, 1), date(2024, 3, 1))
    code = ("import sys\nfrom lab.data.cache import BarCache\nfrom datetime import date\n"
            "c = BarCache(sys.argv[1]); print(len(c.get(None, 'X', date(2024,1,1), date(2024,3,1))))")
    outs = [subprocess.run([sys.executable, "-I", "-c", code, str(db)], capture_output=True, text=True, timeout=60, check=False,
                           env={"PYTHONPATH": "src", "PATH": ""}, cwd=".") for _ in range(3)]
    assert [o.stdout.strip() for o in outs] == ["60", "60", "60"], [o.stderr[-300:] for o in outs]
    assert len(c.read("X")) == 60                      # parent can still use it afterwards


def test_loader_separates_options_and_validates(tmp_path):
    f = tmp_path / "o.yaml"
    f.write_text("positions:\n - {symbol: spy, qty: 10}\n - {symbol: 'spy|2027-06-18|p|480', qty: 2}\n"
                 " - {symbol: 'SPY|2027-06-18|P|480', qty: 1}\n")
    p = load(f)
    assert p.qty == {"SPY": 10.0} and p.options == {"SPY|2027-06-18|P|480": 3.0}
    f.write_text("positions:\n - {symbol: 'SPY|2027-06-18|X|480', qty: 1}\n")
    with pytest.raises(InvalidSpec):
        load(f)
    f.write_text("positions:\n - {symbol: 'SPY|2027-06-18|P|480', qty: 1}\n")
    assert load(f).qty == {} and len(load(f).options) == 1          # options-only portfolio is valid
