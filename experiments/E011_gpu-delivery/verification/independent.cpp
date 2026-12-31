// T025: independent binary heap. Reserve the next unit at each known release,
// so we need neither the radix queue nor a third kind of event for the sink.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

extern "C" int64_t check_wait(const int* pages, int n, int depth, int64_t ticks) {
    using Event = std::pair<int64_t, int>;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> q;
    std::array<int64_t, 20000> unit{};
    std::array<int64_t, 16> channel{};
    int issued = 0, received = 0;
    int64_t release = 0;
    auto reserve = [&](int64_t credit) {
        int p = pages[issued++];
        auto& done = unit[p % unit.size()];
        done = std::max(done, credit) + 20 * 3000000;
        q.emplace(done, p % channel.size());
    };
    for (int j = 0; j < std::min(n, depth); ++j) reserve(0);
    while (!q.empty()) {
        auto [t, link] = q.top();
        q.pop();
        if (link < 16) {
            auto& done = channel[link];
            done = std::max(done, t) + (4096 * 3000 / 192);
            q.emplace(done, 16);
        } else {
            ++received;
            release = std::max(release, t) + ticks;
            if (issued < n) reserve(release);
        }
    }
    assert(issued == n && received == n);
    return release;
}
