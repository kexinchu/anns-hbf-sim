// Single blocking demand from an otherwise idle 16-channel controller.
// Trace order is ascending physical page ID. One tick is 1/3 ns.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
using Tick = std::uint64_t;
constexpr int channels = 16;
constexpr int banks = 20'000;
constexpr int qd = 20'000;
constexpr Tick sense = 60'000;
constexpr Tick transfer = 64;

// A monotone integer-time priority queue. The low five bits carry the channel
// of a completed sense, or the tag of a returned page that releases one credit.
class Events {
public:
    void push(Tick item) {
        bins[bucket(item)].push_back(item);
        ++count;
    }
    bool empty() const { return count == 0; }
    Tick pop() {
        if (bins[0].empty()) {
            unsigned i = 1;
            while (bins[i].empty()) ++i;
            auto& bin = bins[i];
            last = *std::min_element(bin.begin(), bin.end());
            for (Tick key : bin) bins[bucket(key)].push_back(key);
            bin.clear();
        }
        Tick key = bins[0].back();
        bins[0].pop_back();
        --count;
        return key;
    }
private:
    unsigned bucket(Tick key) const {
        const Tick diff = key ^ last;
        return diff == 0 ? 0 : 64U - __builtin_clzll(diff);
    }
    std::array<std::vector<Tick>, 65> bins;
    Tick last = 0;
    int count = 0;
};
}

extern "C" std::int64_t demand_ticks(const std::int64_t* first, const std::int64_t* end, int ranges) {
    if (!ranges) return 0;
    std::array<Tick, banks> sense_until{};
    std::array<Tick, channels> transmit_until{};
    Events events;
    int r = 0;
    std::int64_t page = first[0];
    auto issue = [&](Tick now) {
        auto& unit = sense_until[page % banks];
        unit = std::max(unit,now) + sense;
        events.push((unit << 5) | (page % channels));
        if (++page == end[r] && ++r < ranges) page = first[r];
    };
    for (int i = 0; i < qd && r < ranges; ++i) issue(0);
    Tick now = 0;
    while (!events.empty()) {
        const Tick event = events.pop();
        now = event >> 5;
        const unsigned tag = event & 31;
        if (tag < channels) {
            auto& link = transmit_until[tag];
            link = std::max(now, link) + transfer;
            events.push((link << 5) | channels);
        } else if (r < ranges) {
            issue(now);
        }
    }
    return now;
}
