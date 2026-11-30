# Native C++ kernels (`lab._core`)

RiskLab includes a C++17 extension module that accelerates the numeric hot paths. The Python/numpy code is kept intact as an automatic fallback and as the test oracle.

## Stack

| Component | Detail |
|---|---|
| Language | C++17 |
| Binding | [nanobind](https://github.com/wjakob/nanobind) 3.1.0, `NB_STATIC` |
| Build | CMake 4.2 + Ninja |
| RNG | Counter-based Philox2x64-7; deterministic per seed regardless of thread count |
| Threading | `std::thread` pool; `LAB_NATIVE_THREADS` env (default `min(hw,8)`) |
| Quantile | `std::nth_element` O(n) instead of full sort |

## Kernels

| Header | Exposed as | Description |
|---|---|---|
| `bsm.hpp` | `_core.bsm`, `_core.bsm_price_vec` | BSM pricing + all 6 Greeks; vectorized price batch |
| `iv.hpp` | `_core.implied_vol`, `_core.implied_vol_batch` | Newton/bisection IV; NaN on failure |
| `select.hpp` | `_core.hist_var_es` | Historical VaR/ES via `nth_element` |
| `mc.hpp` | `_core.mc_var_es` | Streaming MC VaR/ES (no paths×N alloc, antithetic) |
| `reval.hpp` | `_core.options_reval` | Batched full-revaluation over T scenarios × M options |
| `hist.hpp` | `_core.batch_hist_var` | Per-column historical VaR on (T×P) P&L matrix |
| `crr.hpp` | `_core.american_crr` | CRR binomial American option (single price buffer) |
| `parallel.hpp` | (internal) | `std::thread` pool `parallel_for` |
| `rng.hpp` | (internal) | Philox2x64-7 counter RNG |

## Benchmarks (2026-11-26)

Machine: Linux 7.0.0-44-generic x86_64, Python 3.14.4, numpy 2.5.5, 8 threads

| Case | Python/numpy | Native (8 threads) | Speedup |
|---|---|---|---|
| `implied_vol` × 1,000 contracts | 13,841 ms | **2.7 ms** | **~5,100×** |
| `american_crr` × 50 options | 904 ms | 310 ms | ~3× |
| `batch_hist_var` 500×50 portfolios | 20.8 ms | 21.1 ms | ~1× (BLAS dominates) |
| fast `compute()` 50 assets | 2.09 ms | 2.03 ms | ~1× |
| slow path (MC+FHS+EVT) 50k paths | 3,067 ms | 3,012 ms | ~1× |

**Key numbers to quote:** implied vol is 5,100× faster — that's scipy's brentq calling Python bsm (which calls scipy norm) versus native Newton/bisection calling an inline C++ erfc formula.

**Why MC and slow-path are similar:** the slow path is dominated by per-asset GARCH fits (`arch` package, not nativizable). MC VaR with ≤50k paths is dominated by the Cholesky matmul; the native kernel uses scalar loops per path (O(N²) each) vs numpy's BLAS matmul for the full (paths×N) matrix — BLAS wins at small path counts. The native MC is preferred at high path counts where the streaming approach avoids the (paths×N) allocation.

## Architecture

```
Python call site
    └── lab.native.HAVE_NATIVE ?
           ├── yes → thin wrapper (np.ascontiguousarray) → lab._core.so → C++ kernel
           └── no  → original numpy/scipy code (unchanged)
```

The GIL is released around every C++ compute block. Python objects are only created after the GIL is reacquired.

## Determinism

- The native MC RNG (Philox2x64-7) is **not** compatible with numpy's MT19937/PCG64. MC results will differ from the numpy fallback for the same seed, but they are statistically equivalent.
- Native results are **bit-identical for any thread count** for a given seed. Philox is a counter-based RNG: `Rng(seed, pair_index)` is fully deterministic regardless of which thread processes which pair.
- Deterministic kernels (BSM, hist VaR/ES, CRR) match the numpy/scipy oracle to `rel=1e-10`.

## How to build

```bash
# Install toolchain once
sudo apt install -y python3.14-dev cmake ninja-build build-essential
.venv/bin/pip install nanobind scikit-build-core

# Build and install into src/lab/
make native

# Verify
lab native-info
```

## How to disable

```bash
LAB_NATIVE=0 lab bench        # force numpy path
LAB_NATIVE=0 pytest           # run tests with numpy fallback
```

## Thread control

```bash
LAB_NATIVE_THREADS=1 lab serve ...    # single-threaded (for spawn workers)
```

The slow-path `ProcessPoolExecutor` workers automatically call `set_threads(1)` on startup to avoid oversubscription.
