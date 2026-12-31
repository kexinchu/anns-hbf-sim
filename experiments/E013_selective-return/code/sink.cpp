#include "spann30_media.cpp"
// Each event retains the page ordinal so different transfer sizes can coexist.
// Tie order at a bank-completion instant is ascending physical request ordinal.
extern "C" std::int64_t deliver(const std::int32_t *pages, int n, int depth, Tick write_ticks,
                                const unsigned char* sizes) {
    std::array<Tick,banks> unit{};
    std::array<Tick,channels> link{};
    Events events;
    int pos=0;
    Tick sink=0;
    auto add=[&](Tick t) {
        auto& u=unit[pages[pos]%banks];
        u=std::max(t,u)+60000000;
        events.push((u<<20)|pos);
        ++pos;
    };
    while(pos<std::min(n,depth)) add(0);
    while(!events.empty()){
        auto v=events.pop();
        Tick now=v>>20;
        int type=(v>>18)&3,i=v&((1<<18)-1);
        if(type==0){
            auto& l=link[pages[i]%channels];
            l=std::max(now,l)+16000*sizes[i];
            events.push((l<<20)|(1<<18)|i);
        } else if (type==1) {
            sink=std::max(sink,now)+write_ticks*sizes[i];
            if(pos<n) {
                if(write_ticks) events.push((sink<<20)|(2<<18));
                else add(now);
            }
        } else if(pos<n) add(now);
    }
    return sink;
}
