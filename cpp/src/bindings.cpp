#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <optional>

#include "lab/bsm.hpp"
#include "lab/iv.hpp"
#include "lab/select.hpp"
#include "lab/mc.hpp"
#include "lab/reval.hpp"
#include "lab/hist.hpp"
#include "lab/crr.hpp"
#include "lab/parallel.hpp"
#include "lab/ring.hpp"
#include "lab/normalizer.hpp"
#include "lab/agg.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// Convenience alias for 1-D and 2-D double arrays
using arr1d = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using arr2d = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using arr1u8 = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using arr1i64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

NB_MODULE(_core, m) {
    m.doc() = "RiskLab native C++ kernels (nanobind, C++17)";
    m.attr("version") = "1.0.0-dev";

    // ── Threading ──────────────────────────────────────────────────────────
    m.def("set_num_threads", &lab::set_num_threads, "n"_a,
          "Set the number of threads used by native kernels (1 = disable).");
    m.def("get_num_threads", &lab::get_num_threads,
          "Get the current number of threads.");

    // ── BSM ────────────────────────────────────────────────────────────────
    m.def("bsm", [](double S, double K, double T, double r, double sigma,
                    bool call, double q) {
        lab::Greeks g;
        { nb::gil_scoped_release rel; g = lab::bsm(S, K, T, r, sigma, call, q); }
        return nb::make_tuple(g.price, g.delta, g.gamma, g.vega, g.theta, g.rho);
    }, "S"_a, "K"_a, "T"_a, "r"_a, "sigma"_a, "call"_a=true, "q"_a=0.0,
       "Returns (price, delta, gamma, vega, theta, rho).");

    m.def("bsm_price_vec", [](arr1d S_arr, double K, double T, double r,
                               double sigma, bool call, double q) {
        std::size_t n = S_arr.shape(0);
        auto* out = new double[n];
        {
            nb::gil_scoped_release rel;
            lab::bsm_price_batch(S_arr.data(), n, K, T, r, sigma, call, q, out);
        }
        // Return as numpy array — use owner capsule
        nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        return nb::ndarray<nb::numpy, double, nb::ndim<1>>(out, {n}, owner);
    }, "S"_a, "K"_a, "T"_a, "r"_a, "sigma"_a, "call"_a=true, "q"_a=0.0,
       "Vectorised BSM price over array of spot scenarios.");

    // ── Implied vol ────────────────────────────────────────────────────────
    m.def("implied_vol", [](double price, double S, double K, double T,
                             double r, bool call, double q) -> double {
        double result;
        { nb::gil_scoped_release rel; result = lab::implied_vol(price, S, K, T, r, call, q); }
        return result;
    }, "price"_a, "S"_a, "K"_a, "T"_a, "r"_a, "call"_a=true, "q"_a=0.0,
       "Implied vol (NaN on failure).");

    m.def("implied_vol_batch", [](arr1d price, arr1d S, arr1d K, arr1d T,
                                   arr1d r, arr1u8 call, arr1d q) {
        std::size_t n = price.shape(0);
        if (S.shape(0) != n || K.shape(0) != n || T.shape(0) != n ||
            r.shape(0) != n || call.shape(0) != n || q.shape(0) != n)
            throw nb::value_error("implied_vol_batch: all arrays must have same length");
        auto* out = new double[n];
        {
            nb::gil_scoped_release rel;
            lab::implied_vol_batch(price.data(), S.data(), K.data(), T.data(),
                                   r.data(), call.data(), q.data(), n, out);
        }
        nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        return nb::ndarray<nb::numpy, double, nb::ndim<1>>(out, {n}, owner);
    }, "price"_a, "S"_a, "K"_a, "T"_a, "r"_a, "call"_a, "q"_a,
       "Batch implied vol (NaN on failure per element).");

    // ── Historical VaR/ES ──────────────────────────────────────────────────
    m.def("hist_var_es", [](arr1d pnl, double conf) {
        std::size_t n = pnl.shape(0);
        // Need mutable copy for nth_element
        std::vector<double> buf(pnl.data(), pnl.data() + n);
        nb::gil_scoped_release rel;
        return lab::hist_var_es(buf.data(), n, conf);
    }, "pnl"_a, "conf"_a=0.99,
       "Historical VaR and ES (positive loss fractions) from a P&L sample.");

    // ── Monte Carlo VaR/ES ─────────────────────────────────────────────────
    m.def("mc_var_es", [](arr1d mu, arr2d L, arr1d w,
                           std::optional<arr1d> gw_opt,
                           std::size_t paths,
                           uint64_t seed, double h, double conf) {
        std::size_t N = mu.shape(0);
        if (L.shape(0) != N || L.shape(1) != N || w.shape(0) != N)
            throw nb::value_error("mc_var_es: mu, L, w must all have length N");
        const double* gw_ptr = nullptr;
        std::vector<double> gw_buf;
        if (gw_opt.has_value()) {
            const arr1d& gw_arr = *gw_opt;
            if (gw_arr.shape(0) != N)
                throw nb::value_error("mc_var_es: gw must have length N");
            gw_buf.assign(gw_arr.data(), gw_arr.data() + N);
            gw_ptr = gw_buf.data();
        }
        nb::gil_scoped_release rel;
        return lab::mc_var_es(mu.data(), L.data(), w.data(), gw_ptr,
                               N, paths, seed, h, conf);
    }, "mu"_a, "L"_a, "w"_a, "gw"_a, "paths"_a, "seed"_a, "h"_a, "conf"_a=0.99,
       "Monte Carlo VaR/ES. gw=None for linear book. Returns (var, es) positive fractions.");

    // ── Options full-revaluation ───────────────────────────────────────────
    m.def("options_reval", [](arr2d R,
                               arr1d S, arr1d K, arr1d Tm, arr1d r, arr1d vol, arr1d q,
                               arr1u8 call_flag, arr1d mult, arr1i64 und,
                               double horizon) {
        std::size_t T = R.shape(0), N = R.shape(1), M = S.shape(0);
        if (K.shape(0)!=M||Tm.shape(0)!=M||r.shape(0)!=M||vol.shape(0)!=M||
            q.shape(0)!=M||call_flag.shape(0)!=M||mult.shape(0)!=M||und.shape(0)!=M)
            throw nb::value_error("options_reval: S,K,Tm,r,vol,q,call,mult,und must all have length M");

        lab::RevalResult res;
        {
            nb::gil_scoped_release rel;
            res = lab::options_reval(R.data(), T, N,
                                     S.data(), K.data(), Tm.data(), r.data(),
                                     vol.data(), q.data(), call_flag.data(),
                                     mult.data(), und.data(), M, horizon);
        }
        // Return pnl_s and Greeks as numpy arrays
        auto make_arr = [](std::vector<double>& v) {
            std::size_t n = v.size();
            double* ptr = v.data();
            // copy to heap-owned array
            double* buf = new double[n];
            std::copy(ptr, ptr + n, buf);
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, {n}, owner);
        };
        return nb::make_tuple(
            make_arr(res.pnl_s),
            make_arr(res.price0),
            make_arr(res.delta),
            make_arr(res.gamma),
            make_arr(res.vega),
            make_arr(res.theta),
            make_arr(res.rho)
        );
    }, "R"_a, "S"_a, "K"_a, "Tm"_a, "r"_a, "vol"_a, "q"_a,
       "call_flag"_a, "mult"_a, "und"_a, "horizon"_a=1.0/252,
       "Batched option full-revaluation. Returns (pnl_s, price0, delta, gamma, vega, theta, rho).");

    // ── Batch historical VaR ───────────────────────────────────────────────
    m.def("batch_hist_var", [](arr2d pnl_mat, double conf) {
        // pnl_mat[T x P]: portfolio P&L returns, one column per portfolio
        std::size_t T = pnl_mat.shape(0), P = pnl_mat.shape(1);
        std::vector<double> result;
        {
            nb::gil_scoped_release rel;
            result = lab::batch_hist_var(pnl_mat.data(), T, P, conf);
        }
        double* buf = new double[P];
        std::copy(result.begin(), result.end(), buf);
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, {P}, owner);
    }, "pnl_mat"_a, "conf"_a=0.99,
       "Per-column historical VaR on a (T x P) P&L matrix.");

    // ── American CRR ───────────────────────────────────────────────────────
    m.def("american_crr", [](double S, double K, double T, double r, double sigma,
                              bool call, double q, int steps) -> double {
        double result;
        { nb::gil_scoped_release rel; result = lab::american_crr(S, K, T, r, sigma, call, q, steps); }
        return result;
    }, "S"_a, "K"_a, "T"_a, "r"_a, "sigma"_a, "call"_a=false, "q"_a=0.0, "steps"_a=400,
       "American option via CRR binomial tree.");

    // ── Tick normalizer ────────────────────────────────────────────────────
    nb::class_<lab::Normalizer>(m, "Normalizer")
        .def(nb::init<double, std::size_t>(), "band"_a=0.25, "dedupe_size"_a=50'000ULL,
             "Stateful tick normalizer (validation, dedup, seq-check, price-band, epoch fencing).")
        .def("process", [](lab::Normalizer& self,
                           const std::string& instrument,
                           double price, double size, double exchange_ts,
                           const std::string& source, int64_t seq,
                           const std::string& trade_id, int64_t epoch) -> int {
            return static_cast<int>(
                self.process(instrument.c_str(), price, size, exchange_ts,
                             source.c_str(), seq, trade_id.c_str(), epoch));
        }, "instrument"_a, "price"_a, "size"_a, "exchange_ts"_a,
           "source"_a, "seq"_a=int64_t{0}, "trade_id"_a="", "epoch"_a=int64_t{0},
           "Returns int: 0=ok 1=bad_value 2=dup 3=price_band 4=stale_seq 5=fenced.")
        .def("get_stats", [](const lab::Normalizer& self) {
            auto s = self.get_stats();
            return nb::make_tuple(s.ok, s.dup, s.bad, s.band, s.stale_seq, s.fenced);
        }, "Returns (ok, dup, bad, band, stale_seq, fenced) counts.")
        .def("reset_stats", &lab::Normalizer::reset_stats)
        .def("reset_state", &lab::Normalizer::reset_state);

    // ── Bar aggregator ─────────────────────────────────────────────────────
    nb::class_<lab::BarAggregator>(m, "BarAggregator")
        .def(nb::init<int, double, int, bool>(),
             "freq_s"_a=1, "lateness_s"_a=2.0,
             "retain_windows"_a=10, "fill_gaps"_a=false,
             "Event-time OHLCV bar aggregator with watermarks and late-tick corrections.")
        .def("process", [](lab::BarAggregator& self,
                           const std::string& instrument,
                           double price, double size,
                           double exchange_ts, int64_t seq) {
            auto bars = self.process(instrument.c_str(), price, size, exchange_ts, seq);
            nb::list out;
            for (auto& b : bars)
                out.append(nb::make_tuple(
                    b.instrument, b.freq_s, b.ts_open,
                    b.open, b.high, b.low, b.close,
                    b.volume, b.n_ticks, b.revision, b.synthetic));
            return out;
        }, "instrument"_a, "price"_a, "size"_a, "exchange_ts"_a, "seq"_a=int64_t{0},
           "Process one tick.  Returns list of closed bars as tuples.")
        .def("flush", [](lab::BarAggregator& self) {
            auto bars = self.flush();
            nb::list out;
            for (auto& b : bars)
                out.append(nb::make_tuple(
                    b.instrument, b.freq_s, b.ts_open,
                    b.open, b.high, b.low, b.close,
                    b.volume, b.n_ticks, b.revision, b.synthetic));
            return out;
        }, "Close all open bars regardless of watermark.")
        .def_prop_ro("dropped_late", &lab::BarAggregator::dropped_late);

    // ── SPSC ring buffer ───────────────────────────────────────────────────
    nb::class_<lab::TickRing>(m, "TickRing")
        .def(nb::init<>(), "Lock-free SPSC ring buffer for raw ticks (65536 slots).")
        .def("push", [](lab::TickRing& self,
                        const std::string& instrument, double price, double size,
                        double exchange_ts, double recv_ts,
                        const std::string& source, int64_t seq,
                        int64_t epoch, const std::string& trade_id) -> bool {
            lab::RawTick t{};
            std::strncpy(t.instrument, instrument.c_str(), sizeof(t.instrument) - 1);
            t.price = price; t.size = size;
            t.exchange_ts = exchange_ts; t.recv_ts = recv_ts;
            std::strncpy(t.source, source.c_str(), sizeof(t.source) - 1);
            t.seq = seq; t.epoch = epoch;
            std::strncpy(t.trade_id, trade_id.c_str(), sizeof(t.trade_id) - 1);
            return self.push(t);
        }, "instrument"_a, "price"_a, "size"_a, "exchange_ts"_a, "recv_ts"_a=0.0,
           "source"_a="", "seq"_a=int64_t{0}, "epoch"_a=int64_t{0}, "trade_id"_a="",
           "Push a tick.  Returns False if full.")
        .def("pop", [](lab::TickRing& self) -> nb::object {
            lab::RawTick t;
            if (!self.pop(t)) return nb::none();
            return nb::make_tuple(
                t.instrument, t.price, t.size,
                t.exchange_ts, t.recv_ts, t.source,
                t.seq, t.epoch, t.trade_id);
        }, "Pop a tick tuple, or None if empty.")
        .def("size",  &lab::TickRing::size)
        .def("empty", &lab::TickRing::empty);
}
