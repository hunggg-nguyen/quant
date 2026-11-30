#pragma once
// American option via Cox-Ross-Rubinstein binomial tree.
// Exact port of american_crr() in src/lab/pricing/options.py.
#include <cmath>
#include <cstddef>
#include <vector>
#include <algorithm>

namespace lab {

inline double american_crr(double S, double K, double T, double r, double sigma,
                            bool call, double q, int steps = 400) noexcept {
    double dt = T / steps;
    double u  = std::exp(sigma * std::sqrt(dt));
    double d  = 1.0 / u;
    double pu = (std::exp((r - q) * dt) - d) / (u - d);
    double disc = std::exp(-r * dt);
    int n = steps;

    // Terminal node prices and option values
    std::vector<double> v(n + 1), prices(n + 1);
    for (int j = 0; j <= n; ++j) {
        prices[j] = S * std::pow(u, n - j) * std::pow(d, j);
        v[j] = call ? std::fmax(prices[j] - K, 0.0)
                    : std::fmax(K - prices[j], 0.0);
    }

    // Backward induction
    for (int i = n - 1; i >= 0; --i) {
        for (int j = 0; j <= i; ++j) {
            prices[j] = S * std::pow(u, i - j) * std::pow(d, j);
            double hold = disc * (pu * v[j] + (1.0 - pu) * v[j + 1]);
            double ex   = call ? std::fmax(prices[j] - K, 0.0)
                               : std::fmax(K - prices[j], 0.0);
            v[j] = std::fmax(hold, ex);
        }
    }
    return v[0];
}

} // namespace lab
