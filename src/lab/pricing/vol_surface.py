"""Implied vol surface: per-slice cubic spline in log-moneyness with flat-forward total-variance
interpolation between expiries. Falls back to a flat realized-vol scalar on bad/missing data."""
from __future__ import annotations

import logging
from math import exp, isfinite, log, sqrt
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from lab.data.options_chain import IVPoint

_log = logging.getLogger(__name__)

_IV_FLOOR = 0.001   # 0.1% — absolute minimum returned
_MIN_SLICE_SPREAD = 0.02   # discard slices whose k-range is < 0.02 (essentially a point)


class VolSlice:
    """One expiry slice: 1D cubic spline over log-moneyness k, with flat extrapolation."""

    __slots__ = ("T", "_spline", "k_max", "k_min")

    def __init__(self, T: float, spline: Any, k_min: float, k_max: float) -> None:
        self.T = T
        self._spline = spline
        self.k_min = k_min
        self.k_max = k_max

    def __call__(self, k: float) -> float:
        k_c = max(self.k_min, min(self.k_max, k))
        iv = float(self._spline(k_c))
        return max(iv, _IV_FLOOR)

    def total_var(self, k: float) -> float:
        """w = IV(k)^2 * T — the quantity that is flat-forward interpolated."""
        iv = self(k)
        return iv * iv * self.T


class VolSurface:
    """Implied vol surface calibrated from a list of IVPoints.

    Interpolation: flat-forward in total variance between expiry slices;
    flat extrapolation beyond the first/last slice.
    Call surface(K, T, S) to get IV for strike K, years-to-expiry T, spot S.
    """

    def __init__(self, slices: list[VolSlice], fallback_iv: float) -> None:
        self._slices = sorted(slices, key=lambda s: s.T)
        self._fallback = max(fallback_iv, _IV_FLOOR)

    # ── calibration ────────────────────────────────────────────────────────────

    @classmethod
    def calibrate(cls, points: list[IVPoint], fallback_iv: float,
                  min_points: int = 3) -> VolSurface:
        """Fit a VolSurface from IVPoints. Returns a flat fallback surface on failure."""
        if not points:
            return cls([], fallback_iv)

        # Group by expiry: bucket = floor(T / (1/365))
        bucket_size = 1.0 / 365.0
        groups: dict[int, list[IVPoint]] = {}
        for pt in points:
            groups.setdefault(int(pt.T / bucket_size), []).append(pt)

        slices: list[VolSlice] = []
        for pts in groups.values():
            if len(pts) < min_points:
                continue
            T = sum(p.T for p in pts) / len(pts)

            pts_sorted = sorted(pts, key=lambda p: p.k)
            k_arr = np.array([p.k for p in pts_sorted])
            iv_arr = np.array([p.iv for p in pts_sorted])
            w_arr = np.array([p.weight for p in pts_sorted])

            # Collapse duplicate k values using weighted average
            k_unique = np.unique(k_arr)
            if len(k_unique) < min_points:
                continue
            if float(k_unique[-1] - k_unique[0]) < _MIN_SLICE_SPREAD:
                continue

            iv_unique = np.array([
                float(np.average(iv_arr[k_arr == ku], weights=w_arr[k_arr == ku]))
                for ku in k_unique
            ])

            try:
                sp = CubicSpline(k_unique, iv_unique, bc_type="not-a-knot", extrapolate=False)
                slices.append(VolSlice(T=T, spline=sp,
                                       k_min=float(k_unique[0]),
                                       k_max=float(k_unique[-1])))
            except Exception as exc:  # noqa: BLE001
                _log.debug("vol_slice_fit_failed T=%.3f err=%s", T, exc)

        if not slices:
            _log.debug("vol_surface_no_slices points=%d fallback=%.3f", len(points), fallback_iv)

        return cls(slices, fallback_iv)

    # ── lookup ─────────────────────────────────────────────────────────────────

    def __call__(self, K: float, T: float, S: float,
                 r: float = 0.05, q: float = 0.0) -> float:
        """Return interpolated IV for strike K, expiry T (years), spot S."""
        if not self._slices or T <= 0 or S <= 0 or K <= 0:
            return self._fallback
        try:
            F = S * exp((r - q) * T)
            if F <= 0:
                return self._fallback
            k = log(K / F)
            iv = self._interp(k, T)
            if isfinite(iv) and 0.005 < iv < 5.0:
                return iv
        except Exception:  # noqa: BLE001, S110
            pass
        return self._fallback

    def _interp(self, k: float, T: float) -> float:
        slices = self._slices
        # Short-end flat extrapolation
        if T <= slices[0].T:
            return slices[0](k)
        # Long-end flat extrapolation
        if T >= slices[-1].T:
            return slices[-1](k)
        # Find bracketing pair
        i = 0
        while i < len(slices) - 1 and slices[i + 1].T <= T:
            i += 1
        s1, s2 = slices[i], slices[i + 1]
        # Flat-forward interpolation in total variance: no calendar arb
        w1 = s1.total_var(k)
        w2 = s2.total_var(k)
        alpha = (T - s1.T) / (s2.T - s1.T)
        w = w1 + (w2 - w1) * alpha
        return sqrt(max(w, 1e-8) / T)

    # ── display helpers ────────────────────────────────────────────────────────

    def atm_term_structure(self) -> list[tuple[float, float]]:
        """List of (T_years, ATM_IV) for each calibrated slice."""
        return [(s.T, s(0.0)) for s in self._slices]

    def smile_at(self, T: float, n_points: int = 11) -> list[tuple[float, float]]:
        """(k, iv) pairs for the nearest slice to T — suitable for display."""
        if not self._slices:
            return []
        s = min(self._slices, key=lambda sl: abs(sl.T - T))
        k_vals = np.linspace(s.k_min, s.k_max, n_points)
        return [(float(kv), s(float(kv))) for kv in k_vals]

    @property
    def n_slices(self) -> int:
        return len(self._slices)
