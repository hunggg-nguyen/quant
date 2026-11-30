#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lab {

// Fixed-size POD tick for the SPSC ring buffer.
struct RawTick {
    char   instrument[64];
    double price;
    double size;
    double exchange_ts;
    double recv_ts;
    char   source[32];
    int64_t seq;
    int64_t epoch;
    char   trade_id[64];
};

// SPSC lock-free ring buffer.  Cap must be a power of 2.
// Producer calls push(); consumer calls pop().  Never blocks; returns false when full/empty.
template<typename T, std::size_t Cap>
struct RingBuffer {
    static_assert((Cap & (Cap - 1)) == 0, "Cap must be a power of 2");
    static constexpr std::size_t MASK = Cap - 1;

    alignas(64) std::atomic<std::size_t> head_{0};
    char _pad0[64 - sizeof(std::atomic<std::size_t>)];
    alignas(64) std::atomic<std::size_t> tail_{0};
    char _pad1[64 - sizeof(std::atomic<std::size_t>)];
    T slots_[Cap];

    bool push(const T& v) noexcept {
        std::size_t h = head_.load(std::memory_order_relaxed);
        std::size_t next = (h + 1) & MASK;
        if (next == tail_.load(std::memory_order_acquire))
            return false;  // full
        slots_[h] = v;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& out) noexcept {
        std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire))
            return false;  // empty
        out = slots_[t];
        tail_.store((t + 1) & MASK, std::memory_order_release);
        return true;
    }

    std::size_t size() const noexcept {
        std::size_t h = head_.load(std::memory_order_acquire);
        std::size_t t = tail_.load(std::memory_order_acquire);
        return (h - t) & MASK;
    }

    bool empty() const noexcept { return size() == 0; }
};

using TickRing = RingBuffer<RawTick, 65536>;  // 65536 slots, ~6MB

} // namespace lab
