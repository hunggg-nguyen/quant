"""Tests for backtest_multi() — multi-method rolling VaR backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lab.errors import InsufficientHistory
from lab.risk.backtest import BacktestSummary, backtest, backtest_multi

# ── helpers ──────────────────────────────────────────────────────────────────

def _synth(n: int = 600, n_assets: int = 3, seed: int = 0) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Synthetic portfolio returns, asset returns, and market values."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    asset_rets = pd.DataFrame(
        rng.normal(0, 0.01, (n, n_assets)),
        columns=[f"A{i}" for i in range(n_assets)],
        index=dates,
    )
    mv = pd.Series({"A0": 50_000.0, "A1": 30_000.0, "A2": 20_000.0})
    nav = mv.sum()
    port_rets = asset_rets @ (mv / nav)
    return port_rets, asset_rets, mv


# ── BacktestSummary ───────────────────────────────────────────────────────────

def test_backtest_summary_dataclass() -> None:
    summary = BacktestSummary(
        name="test", confidence=0.99, window=250,
        date_range=("2020-01-01", "2022-01-01"), results={},
    )
    assert summary.name == "test"
    assert summary.results == {}


# ── single-method matches original backtest() ────────────────────────────────

def test_hist_matches_original() -> None:
    port_rets, asset_rets, mv = _synth()
    conf, window = 0.99, 250
    original = backtest(port_rets, conf, window, "historical")
    multi = backtest_multi(port_rets, asset_rets, mv, conf, window, ["historical"])
    bt = multi["historical"]
    assert bt.n == original.n
    assert bt.exceptions == original.exceptions
    assert abs(bt.kupiec.p_value - original.kupiec.p_value) < 1e-9
    # series must match exactly
    pd.testing.assert_series_equal(bt.series["var"], original.series["var"])
    pd.testing.assert_series_equal(bt.series["exception"], original.series["exception"])


def test_param_matches_original() -> None:
    port_rets, asset_rets, mv = _synth(seed=1)
    conf, window = 0.99, 250
    original = backtest(port_rets, conf, window, "parametric")
    multi = backtest_multi(port_rets, asset_rets, mv, conf, window, ["parametric"])
    bt = multi["parametric"]
    assert bt.exceptions == original.exceptions
    pd.testing.assert_series_equal(bt.series["var"], original.series["var"])


# ── MC rolling ────────────────────────────────────────────────────────────────

def test_mc_breach_rate_reasonable() -> None:
    """At 99% confidence, MC breach rate should be plausibly between 0.3% and 3%."""
    port_rets, asset_rets, mv = _synth(n=700, seed=7)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             ["monte_carlo"], mc_paths=5_000)
    assert "monte_carlo" in results
    bt = results["monte_carlo"]
    breach_rate = bt.exceptions / bt.n
    assert 0.003 <= breach_rate <= 0.03, f"MC breach rate {breach_rate:.3%} outside [0.3%, 3%]"


def test_mc_var_always_positive() -> None:
    port_rets, asset_rets, mv = _synth(n=500)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             ["monte_carlo"], mc_paths=2_000)
    if "monte_carlo" in results:
        assert (results["monte_carlo"].series["var"] >= 0).all()


# ── all default methods ───────────────────────────────────────────────────────

def test_all_methods_return_results() -> None:
    port_rets, asset_rets, mv = _synth(n=700)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             methods=None, mc_paths=2_000)
    assert "historical" in results
    assert "parametric" in results
    assert "monte_carlo" in results


def test_all_methods_series_same_length() -> None:
    port_rets, asset_rets, mv = _synth(n=700)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             methods=["historical", "parametric"], mc_paths=1_000)
    lengths = {m: len(bt.series) for m, bt in results.items()}
    assert len(set(lengths.values())) == 1, f"Series lengths differ: {lengths}"


# ── full-sample methods ───────────────────────────────────────────────────────

def test_evt_full_sample() -> None:
    """EVT should run on sufficient data and return a constant VaR line."""
    port_rets, asset_rets, mv = _synth(n=700, seed=5)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250, ["evt"])
    if "evt" not in results:
        pytest.skip("EVT skipped (insufficient tail exceedances)")
    bt = results["evt"]
    assert len(bt.series) == len(port_rets)
    # full-sample: var is constant
    assert bt.series["var"].nunique() == 1
    assert bt.series["var"].iloc[0] > 0


def test_fhs_full_sample() -> None:
    """FHS should run on sufficient data and return a constant VaR line."""
    port_rets, asset_rets, mv = _synth(n=700, seed=3)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250, ["fhs"])
    if "fhs" not in results:
        pytest.skip("FHS skipped (GARCH failed or sparse data)")
    bt = results["fhs"]
    assert bt.series["var"].nunique() == 1
    assert bt.series["var"].iloc[0] > 0


# ── no look-ahead ────────────────────────────────────────────────────────────

def test_no_lookahead() -> None:
    """VaR forecast at step k must only use returns from [:window+k], not [window+k:]."""
    port_rets, asset_rets, mv = _synth(n=400, seed=9)
    window = 250
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, window,
                             ["historical"])
    bt = results["historical"]
    a = port_rets.to_numpy()
    for k, (_, row) in enumerate(bt.series.iterrows()):
        h = a[k:k + window]  # the window that was used
        expected_var = float(-np.quantile(h, 0.01, method="lower"))
        assert abs(row["var"] - expected_var) < 1e-10, \
            f"Look-ahead at step {k}: got {row['var']:.6f}, expected {expected_var:.6f}"


# ── error handling ────────────────────────────────────────────────────────────

def test_insufficient_history_raises() -> None:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    port_rets = pd.Series(rng.normal(0, 0.01, 300), index=dates)
    asset_rets = pd.DataFrame({"A": port_rets})
    mv = pd.Series({"A": 100_000.0})
    with pytest.raises(InsufficientHistory):
        backtest_multi(port_rets, asset_rets, mv, 0.99, window=250, min_forecasts=100)


def test_empty_methods_uses_defaults() -> None:
    port_rets, asset_rets, mv = _synth(n=700)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             methods=None, mc_paths=1_000)
    assert len(results) >= 1


# ── result structure ──────────────────────────────────────────────────────────

def test_result_series_has_required_columns() -> None:
    port_rets, asset_rets, mv = _synth(n=600)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             ["historical", "parametric"])
    for mname, bt in results.items():
        assert set(bt.series.columns) >= {"ret", "var", "exception"}, \
            f"{mname} missing columns"
        assert (bt.series["var"] >= 0).all(), f"{mname} has negative VaR"
        assert bt.series["exception"].isin([0, 1]).all()


def test_exceptions_matches_series() -> None:
    """bt.exceptions must equal series['exception'].sum()."""
    port_rets, asset_rets, mv = _synth(n=600)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             ["historical", "parametric"])
    for mname, bt in results.items():
        assert bt.exceptions == int(bt.series["exception"].sum()), \
            f"{mname}: exceptions mismatch"


def test_zone_values() -> None:
    port_rets, asset_rets, mv = _synth(n=600)
    results = backtest_multi(port_rets, asset_rets, mv, 0.99, 250,
                             ["historical"])
    for bt in results.values():
        assert bt.zone in ("green", "yellow", "red")


def test_fhs_evt_failures_are_skipped_and_logged(monkeypatch, caplog):
    import logging

    from lab.risk import extra

    def boom(*a, **k):
        raise RuntimeError("forced")
    monkeypatch.setattr(extra, "fhs_var", boom)
    monkeypatch.setattr(extra, "evt_var_es", boom)
    port_rets, asset_rets, mv = _synth(n=500)
    with caplog.at_level(logging.DEBUG, logger="lab.risk.backtest"):
        res = backtest_multi(port_rets, asset_rets, mv, 0.99, 250, ["historical", "fhs", "evt"])
    assert set(res) == {"historical"}
    assert "fhs skipped" in caplog.text and "evt skipped" in caplog.text
