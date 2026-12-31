// Independent audit. Explicit event tuples with a standard binary heap.
// Time unit is one tick per 1/3000 ns. Each job reserves one credit through
// the end of a variable-size receive. Even zero-duration sinks are explicit.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

extern "C" std::int64_t verify_delivery(const int* page,const unsigned* mask,
        int n,int depth,std::int64_t per_row) {
    using Clock=std::int64_t;
    using Event=std::tuple<Clock,int,int>;
    enum Stage {SENSE_DONE,PACKET_READY,GPU_VISIBLE};
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> q;
    std::array<Clock,20000> ready{};
    std::array<Clock,16> link{};
    int unsent=0,available=depth;
    Clock gpu=0,now=0;
    while (unsent<n || !q.empty()) {
        while (available && unsent<n) {
            int i=unsent++;
            --available;
            auto& v=ready[page[i]%20000];
            v=std::max(now,v)+60000000;
            q.emplace(v,SENSE_DONE,i);
        }
        auto [when,stage,id]=q.top();
        q.pop();
        assert(now<=when);
        now=when;
        int count=__builtin_popcount(mask[id]);
        assert(count>=1 && count<=4);
        if (stage==SENSE_DONE) {
            auto& v=link[page[id]%16];
            v=std::max(now,v)+16000*count;
            q.emplace(v,PACKET_READY,id);
        } else if (stage==PACKET_READY) {
            gpu=std::max(gpu,now)+count*per_row;
            q.emplace(gpu,GPU_VISIBLE,id);
        } else {
            ++available;
        }
    }
    assert(available==depth && now==gpu);
    return now;
}
