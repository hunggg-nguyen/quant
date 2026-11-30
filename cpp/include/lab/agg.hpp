#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lab {

struct CBar {
    char   instrument[128];
    int    freq_s;
    double ts_open;
    double open, high, low, close, volume;
    int    n_ticks, revision;
    bool   synthetic;
};

class BarAggregator {
public:
    explicit BarAggregator(int freq_s = 1, double lateness_s = 2.0,
                           int retain_windows = 10, bool fill_gaps = false)
        : freq_s_(freq_s), lateness_s_(lateness_s),
          retain_windows_(retain_windows), fill_gaps_(fill_gaps),
          watermark_(-1e300) {}

    // Returns list of bars that just closed (may be empty).
    std::vector<CBar> process(const char* instrument,
                              double price, double size,
                              double exchange_ts, int64_t seq) {
        int64_t ws_i = static_cast<int64_t>(std::floor(exchange_ts / freq_s_)) * freq_s_;
        double  ws   = static_cast<double>(ws_i);
        std::string key = make_key(instrument, ws_i);

        watermark_ = std::max(watermark_, exchange_ts - lateness_s_);

        // Late correction on a closed bar
        auto closed_it = closed_.find(key);
        if (closed_it != closed_.end()) {
            upd(closed_it->second, price, size, exchange_ts, seq);
            closed_it->second.revision++;
            std::vector<CBar> out;
            out.push_back(make_bar(instrument, ws, closed_it->second));
            return out;
        }

        auto open_it = open_.find(key);
        if (open_it != open_.end()) {
            upd(open_it->second, price, size, exchange_ts, seq);
        } else if (ws + freq_s_ <= watermark_ - retain_windows_ * freq_s_) {
            ++dropped_late_;  // too late even for corrections
        } else {
            Acc a;
            a.o = a.c = a.h = a.lo = price;
            a.o_ts = a.c_ts = exchange_ts;
            a.o_seq = a.c_seq = static_cast<int>(seq);
            a.vol = size; a.n = 1; a.revision = 0;
            open_[key] = a;
        }
        return close_ready();
    }

    std::vector<CBar> flush() {
        watermark_ = 1e300;
        return close_ready();
    }

    int dropped_late() const noexcept { return dropped_late_; }

private:
    struct Acc {
        double o, o_ts; int o_seq;
        double c, c_ts; int c_seq;
        double h, lo, vol; int n; int revision;
    };

    int freq_s_;
    double lateness_s_;
    int retain_windows_;
    bool fill_gaps_;
    double watermark_;
    int dropped_late_{0};

    // key = instrument + '\0' + ws_i (8 bytes little-endian)
    std::unordered_map<std::string, Acc> open_, closed_;
    std::unordered_map<std::string, double> last_close_, last_emitted_ws_;

    static std::string make_key(const char* instrument, int64_t ws_i) {
        std::string k(instrument);
        k.push_back('\0');
        k.append(reinterpret_cast<const char*>(&ws_i), sizeof(ws_i));
        return k;
    }

    static std::pair<std::string, int64_t> split_key(const std::string& k) {
        std::size_t nul = k.find('\0');
        std::string inst = k.substr(0, nul);
        int64_t ws_i = 0;
        std::memcpy(&ws_i, k.data() + nul + 1, sizeof(int64_t));
        return {inst, ws_i};
    }

    static void upd(Acc& a, double price, double size, double ts, int64_t seq) {
        int s = static_cast<int>(seq);
        if (ts < a.o_ts || (ts == a.o_ts && s < a.o_seq))
            { a.o = price; a.o_ts = ts; a.o_seq = s; }
        if (ts > a.c_ts || (ts == a.c_ts && s >= a.c_seq))
            { a.c = price; a.c_ts = ts; a.c_seq = s; }
        a.h  = std::max(a.h,  price);
        a.lo = std::min(a.lo, price);
        a.vol += size; ++a.n;
    }

    static CBar make_bar(const char* inst, double ws, const Acc& a) {
        CBar b{};
        std::strncpy(b.instrument, inst, sizeof(b.instrument) - 1);
        b.ts_open  = ws;
        b.freq_s   = 0;  // filled by caller or left as 0
        b.open     = a.o; b.high = a.h; b.low = a.lo; b.close = a.c;
        b.volume   = a.vol; b.n_ticks = a.n; b.revision = a.revision;
        b.synthetic = false;
        return b;
    }

    std::vector<CBar> close_ready() {
        // Collect keys whose window has closed
        std::vector<std::pair<double, std::string>> ready;
        for (auto& [k, a] : open_) {
            auto [inst, ws_i] = split_key(k);
            double ws = static_cast<double>(ws_i);
            if (ws + freq_s_ <= watermark_)
                ready.emplace_back(ws, k);
        }
        // Sort by window start for determinism
        std::sort(ready.begin(), ready.end());

        std::vector<CBar> out;
        for (auto& [ws, k] : ready) {
            auto node = open_.extract(k);
            Acc& a = node.mapped();
            auto [inst, ws_i] = split_key(k);
            if (fill_gaps_)
                for (auto& g : gaps(inst.c_str(), static_cast<double>(ws_i)))
                    out.push_back(g);
            CBar bar = make_bar(inst.c_str(), static_cast<double>(ws_i), a);
            bar.freq_s = freq_s_;
            closed_[k] = a;
            last_close_[inst] = a.c;
            last_emitted_ws_[inst] = static_cast<double>(ws_i);
            out.push_back(bar);
        }
        evict_old();
        return out;
    }

    void evict_old() {
        double cutoff = watermark_ - retain_windows_ * freq_s_;
        for (auto it = closed_.begin(); it != closed_.end(); ) {
            auto [inst, ws_i] = split_key(it->first);
            double ws = static_cast<double>(ws_i);
            if (ws + freq_s_ < cutoff) it = closed_.erase(it);
            else ++it;
        }
    }

    std::vector<CBar> gaps(const char* inst, double ws) {
        std::vector<CBar> out;
        auto it = last_emitted_ws_.find(inst);
        if (it == last_emitted_ws_.end()) return out;
        double prev = it->second;
        double w = prev + freq_s_;
        while (w < ws) {
            double c = last_close_[inst];
            CBar b{};
            std::strncpy(b.instrument, inst, sizeof(b.instrument) - 1);
            b.freq_s = freq_s_; b.ts_open = w;
            b.open = b.high = b.low = b.close = c;
            b.volume = 0; b.n_ticks = 0; b.revision = 0; b.synthetic = true;
            out.push_back(b);
            w += freq_s_;
        }
        return out;
    }
};

} // namespace lab
