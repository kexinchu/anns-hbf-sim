// E012. One closed-loop pass. The monotone radix queue adapts the existing
// spann30_media.cpp event representation, tagging each outstanding batch.
// One tick is 1/3 ns. Banks, links, queue credits and GPU are global per pass.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

namespace {
using Tick=std::int64_t;
using Key=std::uint64_t;
constexpr int B=20000, C=16, DEVICE=8191, RETURN=4096, SHIFT=13;
constexpr Tick SENSE=60000, TX=64;
class Events {
    std::array<std::vector<Key>,65> bins;
    Key last=0;
    int size=0;
    int bucket(Key k) const {
        Key d=k^last;
        return d==0?0:64-__builtin_clzll(d);
    }
public:
    void push(Tick ts,int tag) {
        Key k=(Key(ts)<<SHIFT)|tag;
        assert(k>=last);
        bins[bucket(k)].push_back(k);
        ++size;
    }
    bool empty() const {return size==0;}
    Key pop() {
        if (bins[0].empty()) {
            int b=1;
            while (bins[b].empty()) ++b;
            auto& row=bins[b];
            last=*std::min_element(row.begin(),row.end());
            for (Key k:row) bins[bucket(k)].push_back(k);
            row.clear();
        }
        Key k=bins[0].back();
        bins[0].pop_back();
        --size;
        return k;
    }
};
enum Stamp {ADMITTED,BEGIN,PUBLISHED,FIRST,DELIVERED,SCORE,FINISH,COUNT};
}

extern "C" void schedule(int n,int window,int depth,const int* pages,const Tick* off,
        const Tick* pre,const Tick* post,Tick* out,Tick* stats) {
    assert(n<=256 && n>0 && window>0 && depth>0 && depth<=B);
    std::array<Tick,B> bank{};
    std::array<Tick,C> link{};
    std::array<Tick,256> left{};
    Events queue;
    auto t=[&](int i,int s)->Tick& {return out[i*COUNT+s];};
    for (int i=0;i<n;++i) {
        left[i]=off[i+1]-off[i];
        assert(left[i]>0 && pre[i]>=0 && post[i]>=0);
        if (i<window) t(i,ADMITTED)=0;
    }
    enum Phase {IDLE,PREPARE,REDUCE};
    Phase gpu=IDLE;
    Tick now=0, index=off[0], busy_start=0;
    int returned_batches=0, published=0, current=0, active_pages=0, active_batches=0;
    // Score completed batches in program order. If blocked, prepare another
    // admitted batch on the same serialized GPU. No device-side clairvoyance.
    auto dispatch=[&]() {
        if (gpu!=IDLE) return;
        if (returned_batches<published && left[returned_batches]==0) {
            gpu=REDUCE;
            t(returned_batches,SCORE)=now;
            queue.push(now+post[returned_batches],DEVICE);
        } else if (published<n && published<returned_batches+window) {
            gpu=PREPARE;
            t(published,BEGIN)=now;
            assert(t(published,ADMITTED)>=0 && now>=t(published,ADMITTED));
            queue.push(now+pre[published],DEVICE);
        }
    };
    // The FIFO may advance to the next published batch while older pages
    // remain in flight. Outstanding credits are global until end of transfer.
    auto pump=[&]() {
        while (current<published && active_pages<depth) {
            if (index==off[current]) {
                t(current,FIRST)=now;
                stats[3]=std::max(stats[3],Tick(++active_batches));
            }
            if (active_pages==0) busy_start=now;
            stats[1]=std::max(stats[1],Tick(++active_pages));
            int page=pages[index++];
            assert(page>=0);
            auto& slot=bank[page%B];
            slot=std::max(slot,now)+SENSE;
            queue.push(slot,((page%C)<<8)|current);
            if (index==off[current+1]) ++current;
        }
    };
    dispatch();
    while (!queue.empty()) {
        Key key=queue.pop();
        now=Tick(key>>SHIFT);
        int tag=key & DEVICE;
        int i=tag&255;
        if (tag<RETURN) {
            // For simultaneous senses on one channel, lower batch index wins.
            auto& lane=link[tag>>8];
            lane=std::max(now,lane)+TX;
            queue.push(lane,RETURN+i);
        } else if (tag<DEVICE) {
            assert(active_pages>0 && left[i]>0);
            ++stats[2];
            if (!--active_pages) stats[0]+=now-busy_start;
            if (!--left[i]) {
                t(i,DELIVERED)=now;
                --active_batches;
                dispatch();
            }
            pump();
        } else {
            assert(gpu!=IDLE);
            if (gpu==PREPARE) {
                t(published++,PUBLISHED)=now;
                pump();
            } else {
                t(returned_batches,FINISH)=now;
                if (returned_batches+window<n) t(returned_batches+window,ADMITTED)=now;
                ++returned_batches;
            }
            gpu=IDLE;
            dispatch();
        }
    }
    assert(returned_batches==n && current==n && active_pages==0 && active_batches==0);
    assert(stats[2]==off[n]-off[0] && stats[1]<=depth && index==off[n]);
}
