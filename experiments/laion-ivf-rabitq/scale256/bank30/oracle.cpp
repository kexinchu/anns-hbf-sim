// Offline cold-demand oracle. Same tick, physical address map and QD as stream30/media.cpp.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int channels=16, banks=20000;
constexpr int64_t sense=60000, transfer=64;
struct Pick { int layer, page; };
struct Channel {
    std::vector<Pick> picks;
    // At gate opening, pages at the jth bank position become ready at j*sense.
    std::vector<int> wave{0};
    size_t head=0;
    int64_t finish=0;
    void refresh(){
        int pages=0;
        finish=0;
        for(int j=int(wave.size())-1;j>=1;--j){
            pages+=wave[j];
            if(wave[j])finish=std::max(finish,j*sense+pages*transfer);
        }
    }
    int remove(){
        const auto p=picks[head++];
        --wave[p.layer];
        refresh();
        return p.page;
    }
    bool available() const {return head<picks.size();}
};
}

extern "C" int choose(const int* required, const uint8_t* eligible, int n, int budget, int* out){
    if(budget<0 || n<0 || n>banks)return -1;
    std::array<int,banks> count{}, avail{};
    std::array<Channel,channels> ch;
    int eligible_count=0;
    for(int i=0;i<n;++i){
        ++count[required[i]%banks];
        if(eligible[i]){++avail[required[i]%banks];++eligible_count;}
    }
    budget=std::min(budget,eligible_count);
    // Keep this lower bound even for adversarial channel placements in which
    // a transfer wave lasts longer than one sense interval.
    int minimal_depth=0;
    for(int b=0;b<banks;++b)if(count[b]){
        int d=count[b];
        minimal_depth=std::max(minimal_depth,d-avail[b]);
        auto &wave=ch[b%channels].wave;
        if(int(wave.size())<=d)wave.resize(d+1);
        for(int j=1;j<=d;++j)++wave[j];
    }
    int already=0;
    for(auto& c:ch)
        for(int j=minimal_depth+1;j<int(c.wave.size());++j)already+=c.wave[j];
    while(already>budget){
        ++minimal_depth;
        for(auto& c:ch)
            if(minimal_depth<int(c.wave.size()))already-=c.wave[minimal_depth];
    }
    // Bank pages are interchangeable. Removing one drops just its bank's top wave.
    for(int i=0;i<n;++i)if(eligible[i]){
        int page=required[i], b=page%banks;
        ch[b%channels].picks.push_back({count[b]--,page});
    }
    for(auto& c:ch){
        std::sort(c.picks.begin(),c.picks.end(),[](auto a,auto b){
            return a.layer==b.layer?a.page<b.page:a.layer>b.layer;
        });
        c.refresh();
    }
    for(int i=0;i<budget;++i){
        // First satisfy the optimal depth cap, then optimize transfer completion.
        int best=-1;
        for(int k=0;k<channels;++k){
            const auto& c=ch[k];
            if(!c.available())continue;
            bool mandatory=c.picks[c.head].layer>minimal_depth;
            if(i<already && !mandatory)continue;
            if(best<0 || c.finish>ch[best].finish)best=k;
        }
        if(best<0)return -2;
        out[i]=ch[best].remove();
    }
    return budget;
}
