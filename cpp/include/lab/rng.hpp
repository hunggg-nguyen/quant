#pragma once
// Counter-based RNG: Philox2x64 (simple, fast, well-tested).
// Each path-pair index gets its own independent stream keyed by (seed, idx).
// Box-Muller pairs for normal variates.
#include <cmath>
#include <cstdint>
#include <utility>

namespace lab {

// Philox2x64-7 (7 rounds): a minimal, well-known counter-based PRNG.
// Reference: "Random123" library (Salmon et al., SC 2011).
struct Philox2x64 {
    uint64_t key;
    uint64_t ctr0, ctr1;

    Philox2x64(uint64_t seed, uint64_t idx) noexcept
        : key(seed), ctr0(idx), ctr1(0) {}

    static uint64_t mulhi(uint64_t a, uint64_t b) noexcept {
        return static_cast<uint64_t>(
            (static_cast<unsigned __int128>(a) * b) >> 64);
    }

    // One round of Philox2x64
    static void round(uint64_t& L, uint64_t& R, uint64_t k) noexcept {
        uint64_t hi = mulhi(0xD2B74407B1CE6EDAULL, L);
        uint64_t lo = 0xD2B74407B1CE6EDAULL * L;
        L = hi ^ k ^ R;
        R = lo;
    }

    std::pair<uint64_t,uint64_t> operator()() noexcept {
        uint64_t L = ctr0, R = ctr1;
        uint64_t k = key;
        // 7 rounds
        for (int i = 0; i < 7; ++i) {
            round(L, R, k);
            k += 0x9E3779B97F4A7C15ULL;
        }
        ++ctr1;  // advance counter
        return {L, R};
    }

    // Convert uint64 to uniform double in [0, 1)
    static double to_double(uint64_t x) noexcept {
        // Use top 53 bits
        return (x >> 11) * (1.0 / (1ULL << 53));
    }

    // Box-Muller: returns two independent standard normals
    std::pair<double,double> normal2() noexcept {
        double u1, u2;
        do {
            auto [a, b] = operator()();
            u1 = to_double(a);
            u2 = to_double(b);
        } while (u1 == 0.0);
        double r = std::sqrt(-2.0 * std::log(u1));
        double th = 2.0 * M_PI * u2;
        return {r * std::cos(th), r * std::sin(th)};
    }
};

// Fork a fresh RNG stream keyed to (seed, path_pair_index).
// Identical for any thread decomposition — deterministic per seed.
inline Philox2x64 fork_rng(uint64_t seed, uint64_t idx) noexcept {
    return Philox2x64(seed, idx);
}

} // namespace lab
