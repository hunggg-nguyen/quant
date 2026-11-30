#pragma once
// Batched option full-revaluation — biggest latency win.
// Port of FastRiskWorker._opt_eval in src/lab/stream/riskworker.py.
#include "bsm.hpp"
#include "parallel.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lab {

struct RevalResult {
    std::vector<double> pnl_s;    // [T]
    std::vector<double> price0;   // [M]
    std::vector<double> delta;    // [M]
    std::vector<double> gamma;    // [M]
    std::vector<double> vega;     // [M]
    std::vector<double> theta;    // [M]
    std::vector<double> rho;      // [M]
};

// R[T x N] c-contiguous row-major: R[t*N + u] is return of underlying u at scenario t.
// S[M], K[M], Tm[M], r[M], vol[M], q[M], call[M], mult[M], und[M] per option m.
// horizon: typically 1/252 (one trading day).
// pnl_s[t] = sum_m { mult[m] * (bsm_price(S[und[m]]*(1+R[t,und[m]]), ...) - price0[m]) }
inline RevalResult options_reval(
    const double*  R,         // [T x N]
    std::size_t    T,
    std::size_t    N,
    const double*  S,         // [M] current spot per underlying (indexed by und[m])
    const double*  K,         // [M]
    const double*  Tm,        // [M] time to expiry (years)
    const double*  r,         // [M]
    const double*  vol,       // [M]
    const double*  q,         // [M]
    const uint8_t* call_flag, // [M]
    const double*  mult,      // [M] signed qty * multiplier
    const int64_t* und,       // [M] index into N underlyings
    std::size_t    M,
    double         horizon    // years to subtract from Tm for scenario pricing
)
{
    RevalResult res;
    res.pnl_s.assign(T, 0.0);
    res.price0.resize(M);
    res.delta.resize(M);
    res.gamma.resize(M);
    res.vega.resize(M);
    res.theta.resize(M);
    res.rho.resize(M);

    // Pre-compute price0 and Greeks at current state
    for (std::size_t m = 0; m < M; ++m) {
        Greeks g = bsm(S[und[m]], K[m], Tm[m], r[m], vol[m], call_flag[m] != 0, q[m]);
        res.price0[m] = g.price;
        res.delta[m]  = g.delta;
        res.gamma[m]  = g.gamma;
        res.vega[m]   = g.vega;
        res.theta[m]  = g.theta;
        res.rho[m]    = g.rho;
    }

    // Parallelize over scenarios t (no write races: each t writes to pnl_s[t])
    parallel_for(T, [&](std::size_t t) {
        double pnl = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            int64_t u = und[m];
            double spot_scen = S[u] * (1.0 + R[t * N + u]);
            double T_scen = Tm[m] - horizon;
            double new_price = bsm(spot_scen, K[m], T_scen, r[m], vol[m],
                                   call_flag[m] != 0, q[m]).price;
            pnl += mult[m] * (new_price - res.price0[m]);
        }
        res.pnl_s[t] = pnl;
    });

    return res;
}

} // namespace lab
