// Independent E004 audit. Ascending owner insertion + 3 stable counting passes.
// Caller supplies original 32-bit ID lists. No precomputed slot arrays or key packing.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <queue>
#include <vector>

extern "C" void assign_slots(int n, const int* members, const int64_t* offsets, int heads,
                              int* owner_slots, int* tuple_slots) {
    using Owners = std::array<int, 3>;
    std::vector<Owners> keys(n, Owners{heads, heads, heads});
    for (int head=0; head<heads; ++head) {
        for (int64_t pos=offsets[head]; pos<offsets[head+1]; ++pos) {
            int id=members[pos];
            assert(id>=0 && id<n);
            auto& key=keys[id];
            auto dst=std::find(key.begin(), key.end(), heads);
            assert(dst != key.end());
            assert(dst==key.begin() || *(dst-1)<head);
            *dst=head;
        }
    }
    std::vector<int> order(n), scratch(n), cursor(heads+2);
    auto stable_counting=[&](int col) {
        std::fill(cursor.begin(),cursor.end(),0);
        for(const auto& key : keys) ++cursor[key[col]+1];
        std::partial_sum(cursor.begin(),cursor.end(),cursor.begin());
        for(int id : order) scratch[cursor[keys[id][col]]++]=id;
        order.swap(scratch);
    };
    std::iota(order.begin(),order.end(),0);
    stable_counting(0);
    for (int i=0; i<n; ++i) owner_slots[order[i]]=i;
    std::iota(order.begin(),order.end(),0);
    for(int col=2; col>=0; --col) stable_counting(col);
    for (int i=0; i<n; ++i) tuple_slots[order[i]]=i;
}

// Unscaled 1/3 ns clock. Explicit heap per event, independent of the radix queue.
extern "C" int64_t barrier(const int* pages, int n, int qd) {
    using Event = std::pair<int64_t,int>;
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> pending;
    std::array<int64_t,20000> bank{};
    std::array<int64_t,16> link{};
    int64_t now=0;
    int next=0, free=qd;
    while (next<n || !pending.empty()) {
        while (next<n && free>0) {
            int page=pages[next++];
            auto& t=bank[page%20000];
            t=std::max(now,t)+60000;
            pending.emplace(t,page%16);
            --free;
        }
        auto [time, channel]=pending.top();
        pending.pop();
        now=time;
        if (channel==16) {
            ++free;
        } else {
            auto& t=link[channel];
            t=std::max(now,t)+64;
            pending.emplace(t,16);
        }
    }
    assert(free==qd);
    return now;
}
