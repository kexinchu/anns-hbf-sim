// Reuse the independent E020 heap and E031 credit/landing witness. Feed only
// bank keys reconstructed from the canonical page trace, never the production FTL.
#include "../../E020_return-path/verification/media.hpp"
#include <array>

namespace {
bool serialize;
std::vector<unsigned char> batch_of;
std::array<std::array<Tick, 4>, 16> ledger;
}

extern "C" void configure(int fifo, const int* cuts) {
    serialize = fifo;
    batch_of.resize(cuts[16]);
    for (int b = 0; b < 16; ++b) {
        std::fill(batch_of.begin() + cuts[b], batch_of.begin() + cuts[b + 1], b);
        ledger[b] = {NEVER, 0, 0, NEVER};
    }
}

extern "C" void batch_ledger(Tick* out) {
    for (auto& entry : ledger)
        out = std::copy(entry.begin(), entry.end(), out);
}

struct BankHeap : RefClock {
    using RefClock::RefClock;
    std::array<Tick, 1024> available{};

    void issue(Tick at, int id) {
        int key = pages[id];
        assert(key >= 0 && key < 1024);
        if (serialize) {
            Tick start = std::max(at, available[key]);
            available[key] = start + read_time;
            auto& row = ledger[batch_of[id]];
            row[1] += start - at;
            row[2] += start > at;
            RefClock::issue(at, id);
        } else {
            ++live;
            peak = std::max(peak, live);
            assert(live <= QD && at <= next());
            sense.push_back({at + read_time, id});
        }
    }

    int event() {
        Tick at = next();
        if (!sense.empty() && sense.front().t == at) {
            int id = sense.front().id;
            auto& row = ledger[batch_of[id]];
            row[0] = std::min(row[0], at - read_time);
            if (!serialize) {
                sense.pop_front();
                accept(at, QD + pages[id] % 16, id);
                return -1;
            }
        }
        int id = RefClock::event();
        if (id >= 0) {
            Tick& first = ledger[batch_of[id]][3];
            first = std::min(first, at);
        }
        return id;
    }
};

// Only substitute the test media implementation in the archived harness.
#define RefClock BankHeap
#include "../../E031_spann-segment-submit/verification/prefix_heap.cpp"
#undef RefClock

// Page 0 and the following page in the same physical bank can be in different
// erase blocks. The second batch also hits two free banks, one on the same
// channel. Its first sense must win before its first submitted page can start.
extern "C" void bank_fixture() {
    const int pages[] = {0, 0, 1, 16};
    const unsigned char lanes[] = {1, 1, 1, 1};
    std::array<int, 17> cuts;
    cuts.fill(4);
    cuts[0] = 0;
    cuts[1] = 1;
    for (int fifo = 0; fifo <= 1; ++fifo) {
        configure(fifo, cuts.data());
        BankHeap clock(pages, lanes);
        clock.issue(0, 0);
        for (int i = 1; i < 4; ++i) clock.issue(1, i);
        std::array<Tick, 4> returns;
        while (clock.live > 0) {
            Tick t = clock.next();
            int id = clock.event();
            if (id >= 0) returns[id] = t;
        }
        assert(ledger[1][0] == 1);
        assert(ledger[1][1] == (fifo ? clock.read_time - 1 : 0));
        assert(ledger[1][2] == fifo);
        assert(returns[0] == clock.read_time + 16000 + 1024);
        assert(returns[1] == (fifo ? 2*clock.read_time : clock.read_time + 16000) + 16000 + 1024);
        assert(ledger[1][3] == *std::min_element(returns.begin() + 1, returns.end()));
    }
}
