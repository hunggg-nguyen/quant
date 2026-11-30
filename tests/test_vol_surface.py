"""Tests for VolSurface calibration + interpolation and OptionsChainFetcher IV computation."""
from __future__ import annotations

import time
from datetime import date, timedelta
from math import exp
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lab.data.options_chain import IVPoint, OptionQuote, OptionsChainFetcher
from lab.pricing.options import bsm
from lab.pricing.vol_surface import VolSurface

# ── helpers ──────────────────────────────────────────────────────────────────

def _make_flat_points(iv: float, n_expiries: int = 3, n_strikes: int = 7) -> list[IVPoint]:
    """Synthetic flat-vol IV grid."""
    pts: list[IVPoint] = []
    for i in range(1, n_expiries + 1):
        T = i * 30 / 365
        for j in range(n_strikes):
            k = -0.15 + j * 0.05
            pts.append(IVPoint(T=T, k=k, iv=iv, weight=1.0))
    return pts


def _make_smile_points(atm_iv: float, skew: float = 0.05) -> list[IVPoint]:
    """Quadratic smile: iv(k) = atm_iv + skew*k + 0.03*k^2."""
    pts: list[IVPoint] = []
    for i in range(1, 5):
        T = i * 30 / 365
        for j in range(9):
            k = -0.20 + j * 0.05
            iv = atm_iv + skew * k + 0.03 * k * k
            pts.append(IVPoint(T=T, k=k, iv=max(iv, 0.05), weight=1.0))
    return pts


# ── VolSurface unit tests ────────────────────────────────────────────────────

class TestVolSurfaceFlat:
    def test_flat_surface_atm(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.20)
        assert surf.n_slices >= 3
        S, r, q = 100.0, 0.05, 0.0
        # ATM: K = F, so k=0; expect close to 0.20
        for T in [30/365, 60/365, 90/365]:
            F = S * exp(r * T)
            iv = surf(F, T, S, r, q)
            assert abs(iv - 0.20) < 0.01, f"Expected ~0.20, got {iv:.4f} at T={T:.3f}"

    def test_flat_atm_term_structure(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.25), fallback_iv=0.25)
        for T_yr, atm_iv in surf.atm_term_structure():
            assert abs(atm_iv - 0.25) < 0.01

    def test_flat_no_calendar_arb(self) -> None:
        """Total variance must be non-decreasing in T at any fixed k."""
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.20)
        S, r, q = 100.0, 0.05, 0.0
        Ts = [30/365, 60/365, 90/365]
        for k_offset in [-0.10, 0.0, 0.10]:
            K = 100.0 * exp(k_offset)
            prev_w = -1.0
            for T in Ts:
                iv = surf(K, T, S, r, q)
                w = iv * iv * T
                assert w >= prev_w - 1e-9, f"Calendar arb at k={k_offset} T={T}"
                prev_w = w


class TestVolSurfaceSmile:
    def test_smile_otm_put_higher_than_atm(self) -> None:
        """With negative skew, OTM puts (k<0) should have higher IV than ATM."""
        pts = _make_smile_points(atm_iv=0.20, skew=-0.05)
        surf = VolSurface.calibrate(pts, fallback_iv=0.20)
        S, r, q = 100.0, 0.05, 0.0
        T = 30 / 365
        F = S * exp(r * T)
        iv_atm = surf(F, T, S, r, q)
        iv_otm_put = surf(F * exp(-0.15), T, S, r, q)
        assert iv_otm_put > iv_atm, "OTM put should have higher IV than ATM with negative skew"

    def test_interpolation_between_slices(self) -> None:
        """IV at a T between two slices should be between the slice IVs."""
        pts = _make_smile_points(atm_iv=0.18, skew=0.0)
        surf = VolSurface.calibrate(pts, fallback_iv=0.18)
        S, r, q = 100.0, 0.05, 0.0
        T1, T2 = 30/365, 60/365
        T_mid = (T1 + T2) / 2
        F = S * exp(r * T_mid)
        iv_mid = surf(F, T_mid, S, r, q)
        iv1 = surf(F, T1, S, r, q)
        iv2 = surf(F, T2, S, r, q)
        lo, hi = min(iv1, iv2), max(iv1, iv2)
        # allow small tolerance for spline
        assert lo - 0.02 <= iv_mid <= hi + 0.02, f"Interpolated IV={iv_mid:.4f} out of range [{lo:.4f}, {hi:.4f}]"


class TestVolSurfaceFallback:
    def test_empty_points_returns_fallback(self) -> None:
        surf = VolSurface.calibrate([], fallback_iv=0.22)
        assert surf(100, 0.5, 100) == pytest.approx(0.22)

    def test_too_few_points_returns_fallback(self) -> None:
        pts = [IVPoint(T=30/365, k=0.0, iv=0.20, weight=1.0)]
        surf = VolSurface.calibrate(pts, fallback_iv=0.22)
        assert surf(100, 0.5, 100) == pytest.approx(0.22)

    def test_bad_inputs_return_fallback(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.18)
        assert surf(0.0, 0.5, 100) == pytest.approx(0.18)   # K=0
        assert surf(100, 0.0, 100) == pytest.approx(0.18)   # T=0
        assert surf(100, 0.5, 0.0) == pytest.approx(0.18)   # S=0

    def test_iv_always_positive(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.15)
        S = 100.0
        for K in [10, 50, 100, 200, 500]:
            for T in [0.01, 0.1, 0.5, 2.0, 5.0]:
                iv = surf(float(K), T, S)
                assert iv > 0, f"Non-positive IV {iv} for K={K} T={T}"
                assert iv < 10.0, f"Implausibly large IV {iv} for K={K} T={T}"


class TestVolSurfaceExtrapolation:
    def test_short_end_extrapolation_flat(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.15)
        S, r, q = 100.0, 0.05, 0.0
        # T well before first slice
        iv_first = surf(100, surf._slices[0].T, S, r, q)
        iv_before = surf(100, surf._slices[0].T * 0.1, S, r, q)
        assert abs(iv_first - iv_before) < 0.001

    def test_long_end_extrapolation_flat(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.15)
        S, r, q = 100.0, 0.05, 0.0
        last_T = surf._slices[-1].T
        iv_last = surf(100, last_T, S, r, q)
        iv_after = surf(100, last_T * 3, S, r, q)
        assert abs(iv_last - iv_after) < 0.001


class TestVolSurfaceSmileAt:
    def test_smile_at_returns_sorted_k(self) -> None:
        surf = VolSurface.calibrate(_make_flat_points(0.20), fallback_iv=0.20)
        smile = surf.smile_at(30/365)
        assert len(smile) > 0
        ks = [k for k, _ in smile]
        assert ks == sorted(ks)

    def test_smile_at_empty_surface(self) -> None:
        surf = VolSurface.calibrate([], fallback_iv=0.20)
        assert surf.smile_at(0.1) == []


# ── OptionsChainFetcher tests ─────────────────────────────────────────────────

class TestOptionsChainFetcher:
    def _make_quotes(self, n_strikes: int = 5) -> list[OptionQuote]:
        today = date.today()
        exp1 = today + timedelta(days=30)
        exp2 = today + timedelta(days=60)
        quotes = []
        S = 100.0
        for expiry in [exp1, exp2]:
            for i in range(n_strikes):
                K = 80.0 + i * 10
                for call in [True, False]:
                    # price from BSM at 20% vol
                    T = (expiry - today).days / 365.0
                    price = bsm(S, K, T, 0.05, 0.20, call, 0.0).price
                    if price < 0.01:
                        continue
                    bid = price * 0.98
                    ask = price * 1.02
                    quotes.append(OptionQuote(
                        underlying="TEST", expiry=expiry, strike=K, call=call,
                        bid=bid, ask=ask, volume=100, open_interest=1000,
                    ))
        return quotes

    def test_compute_ivs_roundtrip(self) -> None:
        """IV computed from BSM prices should round-trip to ~20%."""
        fetcher = OptionsChainFetcher()
        quotes = self._make_quotes()
        S = 100.0
        points = fetcher.compute_ivs(quotes, S, r=0.05, q=0.0)
        assert len(points) > 0
        ivs = [p.iv for p in points]
        assert all(0.15 < iv < 0.30 for iv in ivs), f"IV out of range: {ivs}"

    def test_compute_ivs_filters_bad_quotes(self) -> None:
        """Zero-bid, tiny-mid, and expired quotes should be filtered."""
        today = date.today()
        fetcher = OptionsChainFetcher()
        bad_quotes = [
            OptionQuote("T", today + timedelta(days=30), 100.0, True,
                        bid=0.0, ask=0.0, volume=0, open_interest=0),  # zero
            OptionQuote("T", today + timedelta(days=1), 100.0, True,
                        bid=1.0, ask=1.5, volume=10, open_interest=100),  # too close to expiry
        ]
        points = fetcher.compute_ivs(bad_quotes, 100.0)
        assert points == []

    def test_compute_ivs_wide_spread_filtered(self) -> None:
        """Quote with spread > 50% of mid should be excluded."""
        today = date.today()
        fetcher = OptionsChainFetcher()
        wide = OptionQuote("T", today + timedelta(days=30), 100.0, True,
                           bid=1.0, ask=5.0, volume=1, open_interest=1)
        points = fetcher.compute_ivs([wide], 100.0)
        assert points == []

    def test_ttl_cache(self) -> None:
        """Second fetch within TTL should return cached result without calling yfinance."""
        fetcher = OptionsChainFetcher(ttl_seconds=60)
        quotes = self._make_quotes()
        # Seed the cache manually
        fetcher._cache["SPY"] = (time.time(), quotes)
        # fetch should return cached result without hitting yfinance
        result = fetcher.fetch("SPY", 100.0)
        assert result == quotes

    def test_ttl_expired_refetches(self) -> None:
        """Expired cache entry should trigger a fresh fetch."""
        fetcher = OptionsChainFetcher(ttl_seconds=60)
        quotes = self._make_quotes()
        fetcher._cache["SPY"] = (time.time() - 120, quotes)  # expired

        mock_ticker = MagicMock()
        mock_ticker.options = []   # no expiries → empty result
        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = fetcher.fetch("SPY", 100.0)
        assert result == []  # re-fetched, got empty


# ── Integration: surface from synthetic quotes ───────────────────────────────

class TestEndToEnd:
    def test_surface_from_bsm_quotes(self) -> None:
        """Build a surface from BSM-generated quotes and verify it recovers ~20% vol."""
        today = date.today()
        S, r, q = 150.0, 0.05, 0.0
        fetcher = OptionsChainFetcher()
        quotes = []
        for days in [21, 42, 84, 168]:
            exp = today + timedelta(days=days)
            for K in [130, 140, 150, 160, 170]:
                for call in [True, False]:
                    T = days / 365.0
                    price = bsm(S, K, T, r, 0.20, call, q).price
                    if price < 0.05:
                        continue
                    quotes.append(OptionQuote(
                        underlying="SPY", expiry=exp, strike=K, call=call,
                        bid=price * 0.97, ask=price * 1.03,
                        volume=500, open_interest=5000,
                    ))
        points = fetcher.compute_ivs(quotes, S, r, q)
        assert len(points) >= 6
        surf = VolSurface.calibrate(points, fallback_iv=0.20)
        assert surf.n_slices >= 2
        # ATM IV should be close to 20%
        for T_yr, atm_iv in surf.atm_term_structure():
            assert abs(atm_iv - 0.20) < 0.02, f"ATM IV {atm_iv:.3f} far from 0.20 at T={T_yr:.3f}"

    def test_option_vol_uses_surface_in_riskworker(self) -> None:
        """FastRiskWorker.option_vol() returns surface IV when surface is available."""
        import pandas as pd

        from lab.pricing.spec import OptionSpec
        from lab.stream.riskworker import FastRiskWorker

        S = 150.0
        qty = pd.Series({"SPY": 10.0})
        close = pd.Series({"SPY": S})
        # Minimal returns history
        rng = np.random.default_rng(42)
        rets = pd.DataFrame({"SPY": rng.normal(0, 0.01, 252)})
        worker = FastRiskWorker("test", qty, 0.0, rets, close)

        spec = OptionSpec("SPY", expiry=date.today() + timedelta(days=30),
                          call=True, strike=150.0)
        # Without surface: returns realized vol
        base_iv = worker.option_vol(spec)
        assert base_iv > 0

        # Inject a flat surface at 35% vol
        worker.vol_surfaces["SPY"] = VolSurface.calibrate(
            _make_flat_points(0.35, n_expiries=3), fallback_iv=base_iv
        )
        worker.px[0] = S
        surface_iv = worker.option_vol(spec)
        assert abs(surface_iv - 0.35) < 0.03, f"Expected ~0.35 from surface, got {surface_iv:.4f}"

    def test_option_vol_falls_back_when_surface_absent(self) -> None:
        """With no surface, option_vol() returns realized vol."""
        import pandas as pd

        from lab.pricing.spec import OptionSpec
        from lab.stream.riskworker import FastRiskWorker

        qty = pd.Series({"AAPL": 5.0})
        close = pd.Series({"AAPL": 200.0})
        rng = np.random.default_rng(99)
        rets = pd.DataFrame({"AAPL": rng.normal(0, 0.015, 252)})
        worker = FastRiskWorker("test", qty, 0.0, rets, close)

        spec = OptionSpec("AAPL", expiry=date.today() + timedelta(days=30), call=True, strike=200.0)
        iv = worker.option_vol(spec)
        expected = float(worker.rvol[0])
        assert iv == pytest.approx(expected)
