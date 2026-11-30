#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <string>
#include <unordered_map>

namespace lab {

enum class NormResult : uint8_t {
    ok        = 0,
    bad_value = 1,
    dup       = 2,
    price_band = 3,
    stale_seq  = 4,
    fenced     = 5,
};

struct NormStats {
    uint64_t ok{0}, dup{0}, bad{0}, band{0}, stale_seq{0}, fenced{0};
};

class Normalizer {
public:
    explicit Normalizer(double band = 0.25, std::size_t dedupe_size = 50'000)
        : band_(band), dedupe_size_(dedupe_size) {}

    // Process one tick.  All string args are null-terminated.
    // trade_id="" means no dedup check.  epoch=0 means unfenced.
    NormResult process(const char* instrument,
                       double price, double size,
                       double /*exchange_ts*/,
                       const char* source,
                       int64_t seq,
                       const char* trade_id,
                       int64_t epoch) noexcept {
        // 1. Leader fencing
        if (epoch != 0) {
            auto& mx = max_epoch_[source];
            if (epoch < mx) { ++stats_.fenced; return NormResult::fenced; }
            mx = epoch;
        }
        // 2. Value validation
        if (!std::isfinite(price) || price <= 0.0 ||
            !std::isfinite(size)  || size  <  0.0) {
            ++stats_.bad; return NormResult::bad_value;
        }
        // 3. Dedup by trade_id
        if (trade_id && trade_id[0] != '\0') {
            // key = source + '\0' + instrument + '\0' + trade_id
            std::string key;
            key.reserve(std::strlen(source) + std::strlen(instrument) + std::strlen(trade_id) + 2);
            key.append(source).push_back('\0');
            key.append(instrument).push_back('\0');
            key.append(trade_id);
            if (dedupe_map_.count(key)) {
                ++stats_.dup; return NormResult::dup;
            }
            dedupe_lru_.push_back(std::move(key));
            dedupe_map_[dedupe_lru_.back()] = std::prev(dedupe_lru_.end());
            if (dedupe_lru_.size() > dedupe_size_) {
                dedupe_map_.erase(dedupe_lru_.front());
                dedupe_lru_.pop_front();
            }
        }
        // 4. Stale sequence
        if (seq != 0) {
            std::string sk;
            sk.reserve(std::strlen(source) + std::strlen(instrument) + 1);
            sk.append(source).push_back('\0');
            sk.append(instrument);
            auto& last = last_seq_[sk];
            if (seq <= last) { ++stats_.stale_seq; return NormResult::stale_seq; }
            last = seq;
        }
        // 5. Price band
        auto it = last_px_.find(instrument);
        if (it != last_px_.end()) {
            double prev = it->second;
            if (std::abs(price / prev - 1.0) > band_) {
                ++stats_.band; return NormResult::price_band;
            }
            it->second = price;
        } else {
            last_px_[instrument] = price;
        }
        ++stats_.ok;
        return NormResult::ok;
    }

    NormStats get_stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }
    void reset_state() noexcept {
        last_px_.clear(); last_seq_.clear();
        dedupe_map_.clear(); dedupe_lru_.clear();
        max_epoch_.clear(); stats_ = {};
    }

private:
    double band_;
    std::size_t dedupe_size_;
    NormStats stats_;
    std::unordered_map<std::string, double>  last_px_;
    std::unordered_map<std::string, int64_t> last_seq_;
    std::unordered_map<std::string, int64_t> max_epoch_;
    // LRU dedupe: list = insertion order, map = fast lookup
    std::list<std::string> dedupe_lru_;
    std::unordered_map<std::string,
        std::list<std::string>::iterator> dedupe_map_;
};

} // namespace lab
