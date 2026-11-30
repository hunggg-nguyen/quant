#pragma once
// batch_hist_var: per-column VaR/ES on a (T x P) P&L matrix.
// Port of batch_hist_var in src/lab/risk/extra.py.
#include "select.hpp"
#include "parallel.hpp"
#include <cstddef>
#include <vector>

namespace lab {

// pnl[T x P] c-contiguous row-major.
// Returns var[P] as positive loss fractions.
inline std::vector<double> batch_hist_var(
    const double* pnl, std::size_t T, std::size_t P, double conf)
{
    std::vector<double> result(P);
    parallel_for(P, [&](std::size_t p) {
        // Extract column p into a local buffer (needed for nth_element)
        std::vector<double> col(T);
        for (std::size_t t = 0; t < T; ++t)
            col[t] = pnl[t * P + p];
        auto [v, _] = hist_var_es(col.data(), T, conf);
        result[p] = v;
    });
    return result;
}

} // namespace lab
