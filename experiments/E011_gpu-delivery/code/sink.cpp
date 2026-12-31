// Reuse the original monotone event queue. One tick here is 1/3000 ns.
// Frames move from sense, to their link, to a shared GPU receive port.
// Only the end of landing releases a page credit. A zero-cost sink recovers E009.
#include "spann30_media.cpp"
extern "C" std::int64_t deliver(const std::int32_t *pages, int n, int depth, Tick write_ticks) {
    std::array<Tick,banks> unit{};
    std::array<Tick,channels> link{};
    Events events;
    int pos=0;
    Tick sink=0;
    auto add=[&](Tick t) {
        const auto page=pages[pos++];
        auto& u=unit[page%banks];
        u=std::max(t,u)+60000000;
        events.push((u<<5)|(page%channels));
    };
    while(pos<std::min(n,depth)) add(0);
    while(!events.empty()){
        auto v=events.pop();
        Tick now=v>>5;
        int type=v&31;
        if(type<channels){
            auto& l=link[type];
            l=std::max(now,l)+64000;
            events.push((l<<5)|16);
        } else if (type==16) {
            sink=std::max(sink,now)+write_ticks;
            if (pos<n) {
                if(write_ticks) events.push((sink<<5)|17);
                else add(now);
            }
        } else if(pos<n) add(now);
    }
    return sink;
}
