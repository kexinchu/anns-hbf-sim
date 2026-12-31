// E016: an initially empty, shared HBF controller with staggered FIFO releases.
// Units follow E011: one tick = 1/3000 ns. Full 4 KiB pages, no coalescing.
// Build: g++ -O3 -std=c++17 -shared -fPIC media.cpp -o /tmp/media.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using Tick = std::uint64_t;
constexpr int banks = 20000, channels = 16, qd = 20000;
constexpr Tick sense = 60000000;  // 20 us
constexpr Tick transmit = 64000;  // 4096 B / 192 GB/s
constexpr Tick landing = 4096;    // 4096 B / 3000 GB/s, one shared receiver
constexpr double ticks_per_ms = 3e9;
constexpr Tick last_tick = std::numeric_limits<Tick>::max() >> 5;
constexpr double bad_input = std::numeric_limits<double>::quiet_NaN();

// Monotone integer priority queue as in spann30_media.cpp. Channel tags 0..15
// identify sense completions, tag 16 is the end of a link transfer. Scratch
// capacities are reusable but all event state is reset for each call.
class Events {
    std::array<std::vector<Tick>, 65> bins;
    Tick last = 0;
    int count = 0;
    unsigned bucket(Tick key) const {
        const Tick delta = last ^ key;
        return delta ? 64u - __builtin_clzll(delta) : 0;
    }
public:
    void reset() {
        for (auto &bin : bins) bin.clear();
        last = 0;
        count = 0;
    }
    void push(Tick key) {
        bins[bucket(key)].push_back(key);
        ++count;
    }
    bool empty() const { return count == 0; }
    Tick pop() {
        if (bins[0].empty()) {
            unsigned i = 1;
            while (bins[i].empty()) ++i;
            auto& bin = bins[i];
            last = *std::min_element(bin.begin(), bin.end());
            for (Tick v : bin) bins[bucket(v)].push_back(v);
            bin.clear();
        }
        Tick event = bins[0].back();
        bins[0].pop_back();
        --count;
        return event;
    }
};
}

// Inputs: two n-element contiguous arrays, non-negative page IDs and finite,
// non-negative, nondecreasing release times in ms, in the caller's FIFO order.
// Output: last landing in ms from the batch origin, including initial delay.
// An empty batch returns zero. Invalid input or allocation failure returns NaN.
extern "C" double replay(int n, const std::int32_t* pages, const double* ready_ms) noexcept {
    if (n == 0) return 0.;
    if (n < 0 || !pages || !ready_ms) return bad_input;
    // Reserve time for a completely serialized worst case and rounding.
    const Tick max_ready = last_tick - Tick(n) * (sense + transmit + landing) - 1024;
    if (!(ready_ms[0] >= 0. && ready_ms[n-1] <= double(max_ready) / ticks_per_ms))
        return bad_input;
    for (int j = 0; j < n; ++j)
        if (pages[j] < 0 || (j && !(ready_ms[j] >= ready_ms[j-1]))) return bad_input;

    try {
        thread_local Events events;
        events.reset();
        std::array<Tick, banks> busy{};
        std::array<Tick, channels> link{};
        Tick sink = 0, ready = 0;
        double prev = 0.;
        int i = 0;
        // FIFO pages have nondecreasing release times. Credits become free in
        // monotonically increasing sink-completion order. Pairing the next
        // page with the earliest free credit preserves chronological admission:
        // start[i] = max(ready[i], landing_completion[i-qd]). A future sense
        // can therefore be reserved without letting it bypass an older page.
        auto reserve = [&](Tick credit_at) {
            if (ready_ms[i] != prev) {
                prev = ready_ms[i];
                ready = static_cast<Tick>(std::llround(prev * ticks_per_ms));
            }
            const auto page = pages[i++];
            auto& unit = busy[page % banks];
            unit = std::max(unit, std::max(ready, credit_at)) + sense;
            events.push((unit << 5) | Tick(page % channels));
        };
        while (i < std::min(qd, n)) reserve(0);
        while (!events.empty()) {
            const Tick event = events.pop();
            const Tick now = event >> 5;
            const int tag = event & 31;
            if (tag < channels) {
                auto& t = link[tag];
                t = std::max(now, t) + transmit;
                events.push((t << 5) | channels);
            } else {
                sink = std::max(sink, now) + landing;
                // Landing order cannot change. Reserve the next page directly
                // at this credit's *future* release, never at link completion.
                if (i < n) reserve(sink);
            }
        }
        return double(sink) / ticks_per_ms;
    } catch (...) {
        return bad_input;
    }
}
