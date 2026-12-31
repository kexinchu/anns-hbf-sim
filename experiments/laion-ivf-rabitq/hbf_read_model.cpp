// Reduced rolling-page-server model for read-only benchmarks with large traces.
// Times are picoseconds. Fit the per-request overhead against full EventLab.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
using Tick = std::uint64_t;
constexpr int banks = 32;
#ifndef HBF_READ_QD
#define HBF_READ_QD 8
#endif
constexpr int depth = HBF_READ_QD;
static_assert(depth > 0, "HBF_READ_QD must be positive");
constexpr int lookahead = 64;
constexpr Tick sense = 2'720'000;
constexpr Tick core = 256'000;  // 4 KiB / (16 B/ns)

Tick other = 305'000;
Tick per_channel = 0;
std::array<int, banks> resident = [] {
    std::array<int, banks> pages;
    pages.fill(-1);
    return pages;
}();
std::unordered_set<int> sensed;

struct Slot {
    Tick until = 0;
    int bank = -1;
};
}

extern "C" void set_timing(Tick overhead, Tick channel) {
    other = overhead;
    per_channel = channel;
}

extern "C" void reset(bool cold) {
    sensed.clear();
    if (cold) resident.fill(-1);
}

extern "C" Tick estimate(const int* pages, int size, Tick* counts) {
    std::array<Slot, depth> slots;
    std::array<int, banks> busy{};
    std::array<Tick, banks> bank_ready{};
    std::array<Tick, 2> channel_ready{};
    std::vector<int> window;
    window.reserve(lookahead);
    int next = 0;
    Tick now = 0;
    counts[0] = counts[1] = 0;
    auto refill = [&] {
        while (window.size() < lookahead && next < size) window.push_back(pages[next++]);
    };
    refill();
    while (!window.empty()) {
        for (auto& slot : slots) {
            if (slot.bank >= 0 && slot.until == now) {
                --busy[slot.bank];
                slot.bank = -1;
            }
        }
        for (auto& slot : slots) {
            if (slot.bank >= 0 || window.empty()) continue;
            auto it = std::find_if(window.begin(), window.end(), [&](int page) {
                return busy[page % banks] == 0;
            });
            if (it == window.end()) it = window.begin();
            const int page = *it;
            window.erase(it);
            refill();
            const int bank = page % banks;
            const int channel = bank % 2;
            const bool hit = resident[bank] == page;
            if (!hit) {
                ++counts[0];
                if (!sensed.insert(page).second) ++counts[1];
            }
            resident[bank] = page;
            Tick sensed_at = std::max(now, bank_ready[bank]) + (hit ? 0 : sense);
            bank_ready[bank] = sensed_at;
            Tick data_done = std::max(sensed_at, channel_ready[channel]) + per_channel;
            channel_ready[channel] = data_done;
            slot = {data_done + core + other, bank};
            ++busy[bank];
        }
        if (!window.empty()) {
            Tick earliest = UINT64_MAX;
            for (const auto& slot : slots)
                if (slot.bank >= 0) earliest = std::min(earliest, slot.until);
            now = earliest;
        }
    }
    for (const auto& slot : slots) now = std::max(now, slot.until);
    return now;
}
