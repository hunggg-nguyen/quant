#pragma once
// Implied volatility: Newton on vega with bisection fallback.
// Exact NaN semantics match Python implied_vol().
#include "bsm.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace lab {

inline double implied_vol(double price, double S, double K, double T,
                          double r, bool call, double q) noexcept {
    if (T <= 0.0 || price <= 0.0) return std::numeric_limits<double>::quiet_NaN();

    double Tclamp = T > 0.0 ? T : 0.0;
    double fwd = S * std::exp(-q * Tclamp) - K * std::exp(-r * Tclamp);
    double lo_b = std::fmax(call ? fwd : -fwd, 0.0);
    double hi_b = call ? S * std::exp(-q * Tclamp) : K * std::exp(-r * Tclamp);

    if (price < lo_b - 1e-12 || price > hi_b + 1e-12)
        return std::numeric_limits<double>::quiet_NaN();

    // Newton–Raphson with vega guard
    double sig = 0.2;  // initial guess
    for (int i = 0; i < 50; ++i) {
        Greeks g = bsm(S, K, T, r, sig, call, q);
        double diff = g.price - price;
        if (std::fabs(diff) < 1e-10) return sig;
        if (g.vega < 1e-12) break;  // near-zero vega → switch to bisection
        sig -= diff / g.vega;
        if (sig <= 1e-6 || sig >= 10.0) { sig = std::clamp(sig, 1e-6, 10.0); break; }
    }

    // Bisection fallback: bracket [1e-6, 10.0]  (Python uses brentq(f, 1e-6, 10.0))
    double lo = 1e-6, hi = 10.0;
    double flo = bsm(S, K, T, r, lo, call, q).price - price;
    double fhi = bsm(S, K, T, r, hi, call, q).price - price;
    if (flo * fhi > 0.0) return std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 100; ++i) {
        double mid = 0.5 * (lo + hi);
        double fm  = bsm(S, K, T, r, mid, call, q).price - price;
        if (std::fabs(fm) < 1e-10 || (hi - lo) < 1e-12) return mid;
        if (flo * fm < 0.0) { hi = mid; fhi = fm; }
        else                { lo = mid; flo = fm; }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// Batch version — parallelised by caller
inline void implied_vol_batch(const double* price, const double* S, const double* K,
                               const double* T,    const double* r,
                               const uint8_t* call, const double* q,
                               std::size_t n, double* out) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = implied_vol(price[i], S[i], K[i], T[i], r[i], call[i] != 0, q[i]);
}

} // namespace lab
