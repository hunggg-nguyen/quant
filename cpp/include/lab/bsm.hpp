#pragma once
// Black-Scholes-Merton pricing and Greeks — exact port of src/lab/pricing/options.py
// norm_cdf via erfc (no libm dependency on erf_s).
#include <cmath>
#include <cstdint>

namespace lab {

struct Greeks {
    double price, delta, gamma, vega, theta, rho;
};

inline double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * M_SQRT1_2);
}
inline double norm_pdf(double x) noexcept {
    return M_SQRT1_2 * M_2_SQRTPI * 0.5 * std::exp(-0.5 * x * x);
    // = exp(-0.5*x*x) / sqrt(2*pi)
}

// Exact port of Python bsm() — matches every edge case
inline Greeks bsm(double S, double K, double T, double r, double sigma,
                  bool call, double q) noexcept {
    const double sgn = call ? 1.0 : -1.0;
    if (T <= 0.0 || sigma <= 0.0) {
        double Tclamp = T > 0.0 ? T : 0.0;
        double fwd = S * std::exp(-q * Tclamp) - K * std::exp(-r * Tclamp);
        double price = std::fmax(sgn * fwd, 0.0);
        bool itm = call ? (S > K) : (S < K);
        double d = sgn * (itm ? 1.0 : 0.0) * std::exp(-q * Tclamp);
        return {price, d, 0.0, 0.0, 0.0, 0.0};
    }
    double sq = sigma * std::sqrt(T);
    double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq;
    double d2 = d1 - sq;
    double eq = std::exp(-q * T), er = std::exp(-r * T);
    double Nd1 = norm_cdf(sgn * d1), Nd2 = norm_cdf(sgn * d2);
    double nd1 = norm_pdf(d1);
    double price = sgn * (S * eq * Nd1 - K * er * Nd2);
    double delta = sgn * eq * Nd1;
    double gamma = eq * nd1 / (S * sq);
    double vega  = S * eq * nd1 * std::sqrt(T);
    double theta = (-S * eq * nd1 * sigma / (2.0 * std::sqrt(T))
                    - sgn * r * K * er * Nd2
                    + sgn * q * S * eq * Nd1);
    double rho   = sgn * K * T * er * Nd2;
    return {price, delta, gamma, vega, theta, rho};
}

// Vectorized price-only over S array (port of bsm_vec)
inline void bsm_price_batch(const double* S, std::size_t n,
                             double K, double T, double r, double sigma,
                             bool call, double q,
                             double* out) noexcept {
    const double sgn = call ? 1.0 : -1.0;
    if (T <= 0.0 || sigma <= 0.0) {
        double Tclamp = T > 0.0 ? T : 0.0;
        double Ke = K * std::exp(-r * Tclamp);
        double eq = std::exp(-q * Tclamp);
        for (std::size_t i = 0; i < n; ++i) {
            double fwd = S[i] * eq - Ke;
            out[i] = std::fmax(sgn * fwd, 0.0);
        }
        return;
    }
    double sq = sigma * std::sqrt(T);
    double eq = std::exp(-q * T), er = std::exp(-r * T);
    double base = (r - q + 0.5 * sigma * sigma) * T;
    double logK = std::log(K);
    for (std::size_t i = 0; i < n; ++i) {
        double d1 = (std::log(S[i]) - logK + base) / sq;
        double d2 = d1 - sq;
        out[i] = sgn * (S[i] * eq * norm_cdf(sgn * d1) - K * er * norm_cdf(sgn * d2));
    }
}

} // namespace lab
