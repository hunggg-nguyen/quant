from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from lab.errors import InsufficientHistory
from lab.risk.backtest import backtest, christoffersen, kupiec, traffic_light
from lab.risk.limits import check
from lab.risk.stress import beta_shock, historical, hypothetical


def test_kupiec_matches_scipy_loglik():
    n, x, p = 250, 10, 0.01
    e = np.zeros(n, int)
    e[:x] = 1
    lr = -2 * (binom.logpmf(x, n, p) - binom.logpmf(x, n, x / n))
    assert kupiec(e, p).stat == pytest.approx(lr)
    assert kupiec(np.zeros(250, int), 0.01).stat == pytest.approx(-2 * 250 * np.log(0.99))
    assert kupiec(np.array([1] * 3 + [0] * 297), 0.01).p_value == pytest.approx(1.0, abs=1e-9)


def test_christoffersen_detects_clustering():
    clustered = np.zeros(500, int)
    clustered[100:110] = 1
    spread = np.zeros(500, int)
    spread[::50] = 1
    assert christoffersen(clustered, 0.02)[0].p_value < 0.01
    assert christoffersen(spread, 0.02)[0].p_value > 0.05


def test_traffic_light_basel_250():
    assert traffic_light(4, 250, 0.01) == "green"
    assert traffic_light(7, 250, 0.01) == "yellow"
    assert traffic_light(12, 250, 0.01) == "red"


def test_backtest_calibrated_on_normal_data_and_no_lookahead():
    r = pd.Series(np.random.default_rng(3).normal(0, 0.01, 1500),
                  index=pd.date_range("2020-01-01", periods=1500))
    bt = backtest(r, 0.99, 250, "parametric")
    assert bt.n == 1250 and bt.kupiec.p_value > 0.05 and bt.zone != "red"
    # no look-ahead: making the LAST return catastrophic must not change earlier forecasts
    r2 = r.copy()
    r2.iloc[-1] = -0.5
    bt2 = backtest(r2, 0.99, 250, "parametric")
    assert np.allclose(bt.series["var"].iloc[:-1], bt2.series["var"].iloc[:-1])
    assert bt2.series["exception"].iloc[-1] == 1
    with pytest.raises(InsufficientHistory):
        backtest(r.iloc[:300])


def test_stress_historical_hypothetical_and_coverage():
    idx = pd.date_range("2020-01-01", "2020-06-01", freq="D", tz="UTC")
    a = pd.Series(np.linspace(100, 50, len(idx)), index=idx)
    mv = pd.Series({"A": 1000.0, "NEW": 500.0})
    res = historical("t", mv, {"A": a, "NEW": a["2020-05-01":]}, date(2020, 2, 1), date(2020, 3, 1), 1500)
    exp = a[:"2020-03-01"].iloc[-1] / a[:"2020-02-01"].iloc[-1] - 1
    assert res.pnl["A"] == pytest.approx(1000 * exp) and res.missing == ["NEW"]
    assert res.coverage == pytest.approx(1000 / 1500)
    h = hypothetical("h", pd.Series({"A": 1000.0, "S": -500.0}), {"A": -0.2, "S": -0.2}, 500)
    assert h.total == pytest.approx(-200 + 100)


def test_beta_shock_and_limits():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, 500)
    rets = pd.DataFrame({"M": m, "B": 2 * m + rng.normal(0, 1e-4, 500)})
    res = beta_shock("b", pd.Series({"B": 100.0}), rets, "M", -0.1, 100)
    assert res.total == pytest.approx(100 * 2 * -0.1, rel=0.02)
    br = check(100.0, 0.05, pd.Series({"A": 120.0, "B": 120.0}))
    assert {b.rule.split(":")[0] for b in br} == {"var_pct_nav", "leverage", "single_name"}


def test_stress_zero_nav_returns_zero_pct_not_crash():
    h = hypothetical("z", pd.Series({"A": 100.0, "B": -100.0}), {"A": -0.1}, 0.0)
    assert h.total == pytest.approx(-10.0) and h.pct_nav == 0.0
