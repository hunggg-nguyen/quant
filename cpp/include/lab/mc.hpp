#pragma once
// Streaming Monte Carlo VaR/ES — no (paths x N) allocation.
// Exact semantics match Python var() MC branch in src/lab/risk/var.py.
#include "rng.hpp"
#include "select.hpp"
#include "parallel.hpp"
#include <cmath>
#include <cstddef>
#include <vector>
#include <mutex>

namespace lab {

// mu[N], L[N*N row-major lower-triangular], w[N], gw[N] (nullable), h, paths, seed, conf
// Returns (var, es) as positive loss fractions.
// Antithetic: draw half = paths//2 normal pairs, mirror them.
inline std::pair<double,double> mc_var_es(
    const double* mu, const double* L, const double* w,
    const double* gw,            // may be nullptr
    std::size_t N, std::size_t paths, uint64_t seed, double h, double conf)
{
    std::size_t half = paths / 2;
    // pnl buffer: 2*half elements (antithetic pairs)
    std::vector<double> pnl(2 * half);

    parallel_for(half, [&](std::size_t j) {
        // Fork an independent RNG for this path pair
        Philox2x64 rng = fork_rng(seed, j);

        // Draw N normals (ceil(N/2) Box-Muller calls)
        std::vector<double> z(N);
        for (std::size_t i = 0; i < N; i += 2) {
            auto [a, b] = rng.normal2();
            z[i] = a;
            if (i + 1 < N) z[i + 1] = b;
        }

        // x = L z  (lower-triangular matvec, row-major)
        std::vector<double> x(N, 0.0);
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t k = 0; k <= i; ++k)
                x[i] += L[i * N + k] * z[k];

        // Antithetic pair: sign +1 and -1
        for (int sgn_idx = 0; sgn_idx < 2; ++sgn_idx) {
            double sign = sgn_idx == 0 ? 1.0 : -1.0;
            double p = 0.0;
            double sqrth = std::sqrt(h);
            for (std::size_t i = 0; i < N; ++i) {
                double r = mu[i] * h + sign * sqrth * x[i];
                p += w[i] * r;
                if (gw) p += 0.5 * gw[i] * r * r;
            }
            pnl[2 * j + sgn_idx] = p;
        }
    });

    return hist_var_es(pnl.data(), pnl.size(), conf);
}

} // namespace lab
