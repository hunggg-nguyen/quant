#pragma once
// Historical VaR/ES via nth_element — exact semantics of Python _hist().
// VaR and ES are returned as POSITIVE loss fractions.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace lab {

// pnl: array of portfolio returns (can be negative = losses).
// conf: e.g. 0.99.
// Returns (var, es) as positive loss fractions, matching Python _hist().
//   q  = np.quantile(pnl, 1-conf, method="lower")
//   => order stat at index k = floor((n-1)*(1-conf))   [0-based]
//   VaR = -q
//   ES  = -mean(pnl[pnl <= q])  (includes ties)
inline std::pair<double,double> hist_var_es(double* pnl, std::size_t n, double conf) {
    if (n == 0) return {0.0, 0.0};
    // k = floor((n-1)*(1-conf)), matching np.quantile method="lower"
    std::size_t k = static_cast<std::size_t>(std::floor(static_cast<double>(n - 1) * (1.0 - conf)));
    if (k >= n) k = n - 1;

    std::vector<double> buf(pnl, pnl + n);
    std::nth_element(buf.begin(), buf.begin() + k, buf.end());
    double q = buf[k];

    // ES: mean of all values <= q (ties included), matching Python
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (pnl[i] <= q) { sum += pnl[i]; ++cnt; }
    }
    double es = cnt > 0 ? -(sum / static_cast<double>(cnt)) : -q;
    return {-q, es};
}

} // namespace lab
