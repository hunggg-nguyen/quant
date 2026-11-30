#pragma once
// Minimal std::thread pool for parallel_for.
// Thread count controlled by LAB_NATIVE_THREADS env or set_num_threads().
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace lab {

inline int& _num_threads_ref() noexcept {
    static int n = []() -> int {
        const char* env = std::getenv("LAB_NATIVE_THREADS");
        if (env) {
            int v = std::atoi(env);
            if (v >= 1) return v;
        }
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        return hw > 0 ? std::min(hw, 8) : 1;
    }();
    return n;
}

inline int get_num_threads() noexcept { return _num_threads_ref(); }
inline void set_num_threads(int n) noexcept { _num_threads_ref() = std::max(1, n); }

// parallel_for: calls fn(i) for i in [0, n).
// Deterministic: each chunk writes to its own output — no cross-thread races needed
// as long as fn doesn't share mutable state across different i values.
template<typename Fn>
inline void parallel_for(std::size_t n, Fn fn) {
    int nt = _num_threads_ref();
    if (nt <= 1 || n <= 1) {
        for (std::size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::size_t nth = static_cast<std::size_t>(nt);
    std::size_t chunk = (n + nth - 1) / nth;
    std::vector<std::thread> threads;
    threads.reserve(nth);
    for (std::size_t t = 0; t < nth; ++t) {
        std::size_t lo = t * chunk;
        std::size_t hi = std::min(lo + chunk, n);
        if (lo >= n) break;
        threads.emplace_back([lo, hi, &fn]() {
            for (std::size_t i = lo; i < hi; ++i) fn(i);
        });
    }
    for (auto& th : threads) th.join();
}

} // namespace lab
