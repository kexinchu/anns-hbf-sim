// Independent event replay using the E020 heap bank/channel/ACK model. Inputs
// are ordered GPU SQs and recorded prefix-publication and score-release times.
#include "../../E020_return-path/verification/media.hpp"
#include <array>
#include <set>
#include <unordered_map>

using Hit = std::array<Tick,8>;
using Eviction = std::array<Tick,7>;
namespace {
enum Metric { reads, bytes, hits, flight, resident, extended_roots, extended_slot_ticks,
              max_extension, occupied_slot_ticks, peak_slots, peak_leases, peak_pins,
              inspected, provisional, consumed, evicted, peak_pending, evicted_roots,
              evicted_ticks, early_flight, early_resident, expired, min_lag, total_lag, max_lag };
struct Pin { int root; Tick at; bool in_flight; };
}

extern "C" void audit_clock(int mode, int base, int batches, const int* cuts, const int* page,
    const unsigned char* first, const unsigned char* width, int grain, int nranges,
    const int* range_end, const Tick* range_at, int nslabs, const int* slab_end,
    const Tick* release_at, int nhits, const Hit* witnesses, int nevictions,
    const Eviction* evictions, int nprobe, const Tick* probes, Tick* writes, Tick* gate_out, Tick* group_out, Tick* counts) {
    const int n=cuts[batches], cap=2*grain;
    assert(slab_end[nslabs]==n && range_end[nranges]==n);
    std::vector<int> service_key(n), root(n,-1), previous(n,-1), refs(n), waiter(n,-1), slab(n), slot(n);
    std::vector<Tick> returned(n,NEVER);
    std::vector<int> remaining(nslabs), free_slots;
    for (int b=0;b<batches;++b) {
        int p=b ? cuts[b-1] : 0;
        for (int i=cuts[b];i<cuts[b+1];++i) {
            service_key[i]=page[i]%1024;
            if (!b) continue;
            while(p<cuts[b] && page[p]<page[i]) ++p;
            if(p<cuts[b] && page[p]==page[i]) previous[i]=p;
        }
    }
    std::vector<std::tuple<Tick,int,int>> events;
    for(int r=0;r<nranges;++r) events.emplace_back(range_at[r],0,r);
    for(int s=0;s<nslabs;++s) {
        remaining[s]=slab_end[s+1]-slab_end[s];
        assert(remaining[s]>0 && remaining[s]<=grain);
        std::fill(slab.begin()+slab_end[s],slab.begin()+slab_end[s+1],s);
        events.emplace_back(release_at[s],1,s);
    }
    for(int j=0;j<nprobe;++j) events.emplace_back(probes[j],2,j);
    std::sort(events.begin(),events.end());
    RefClock clock(service_key.data(),width);
    int next=0,visible=0,next_range=0,leases=0,live=0,nh=0,ne=0,allocated=0,pinned=0;
    std::unordered_map<int,Pin> tentative;
    std::unordered_map<int,int> root_to_pending;
    std::set<std::pair<int,int>> reclaimable; // Physical slot ID then tentative consumer.
    Tick last=0;
    counts[min_lag]=NEVER;
    auto account=[&](Tick t) {
        assert(t>=last && live<=cap && (mode==2 || live<=leases*grain) && leases<=2 && live>=0);
        counts[occupied_slot_ticks]+=(t-last)*live;
        last=t;
    };
    auto covers=[&](int src,int dest) {
        return src>=0 && first[src]<=first[dest] && first[src]+width[src]>=first[dest]+width[dest];
    };
    auto source=[&](int i) {
        int parent=previous[i],old=parent<0 ? -1 : root[parent];
        return old>=0 && refs[old] && covers(old,i) ? old : -1;
    };
    auto deliver=[&](int i,Tick t) {
        auto s=slab[i];
        assert(--remaining[s]>=0);
        if(!remaining[s]) group_out[s]=t;
    };
    auto release_last=[&](int old, Tick t) {
        assert(refs[old]==0 && returned[old]<=t);
        Tick extension=t-release_at[slab[old]];
        assert(extension>=0);
        if(extension>0) {
            counts[extended_slot_ticks]+=extension;
            counts[max_extension]=std::max(counts[max_extension],extension);
        }
        --live;
        free_slots.push_back(slot[old]);
    };
    auto evict=[&](Tick t) {
        assert(!reclaimable.empty() && ne<nevictions);
        auto [id,i]=*reclaimable.begin();
        Pin pin=tentative.at(i);
        int old=pin.root;
        assert(refs[old]==1 && slot[old]==id && root_to_pending.at(old)==i);
        Eviction computed={base+i,base+previous[i],base+old,pin.at,returned[old],release_at[slab[old]],t};
        assert(computed==evictions[ne++]);
        ++counts[evicted];
        ++counts[evicted_roots];
        counts[evicted_ticks]+=t-release_at[slab[old]];
        reclaimable.erase(reclaimable.begin());
        tentative.erase(i);
        root_to_pending.erase(old);
        --refs[old];
        --pinned;
        release_last(old,t);
    };
    auto issue=[&](Tick t) {
        while(next<visible) {
            int i=next,s=slab[i],p=previous[i];
            bool first_in_slab=i==slab_end[s];
            if(first_in_slab && leases==2) break;
            auto pin=tentative.find(i);
            bool early=pin!=tentative.end();
            int old=early ? pin->second.root : (mode ? source(i) : -1);
            if(old<0 && clock.live==QD) break;
            if(old<0 && live==cap) evict(t);
            if(first_in_slab) ++leases;
            if(i==range_end[next_range]) gate_out[2*next_range]=t;
            if(i+1==range_end[next_range+1]) {
                gate_out[2*next_range+1]=t;
                ++next_range;
            }
            if(mode==1 && covers(p,i) && release_at[slab[p]]<=t) {
                Tick lag=t-release_at[slab[p]];
                ++counts[expired];
                counts[min_lag]=std::min(counts[min_lag],lag);
                counts[max_lag]=std::max(counts[max_lag],lag);
                counts[total_lag]+=lag;
            }
            if(old>=0) {
                Tick lookup=early ? pin->second.at : t;
                bool missing_ack=early ? pin->second.in_flight : returned[old]==NEVER;
                root[i]=old;
                if(early) {
                    ++counts[consumed];
                    ++counts[missing_ack ? early_flight : early_resident];
                    tentative.erase(pin);
                    root_to_pending.erase(old);
                    reclaimable.erase({slot[old],i});
                } else {
                    ++refs[old];
                }
                assert(nh<nhits);
                const auto& h=witnesses[nh++];
                assert(h[0]==i+base && h[1]==p+base && h[2]==old+base && h[3]==lookup);
                assert(h[5]==release_at[slab[old]] && h[6]==release_at[slab[p]] && h[7]==release_at[s]);
                ++counts[hits];
                ++counts[missing_ack ? flight : resident];
                if(returned[old]==NEVER) {
                    assert(waiter[old]==-1);
                    waiter[old]=i;
                } else {
                    deliver(i,t);
                }
            } else {
                root[i]=i;
                assert(!refs[i]);
                refs[i]=1;
                ++live;
                if(free_slots.empty()) slot[i]=allocated++;
                else { slot[i]=free_slots.back(); free_slots.pop_back(); }
                assert(allocated<=cap);
                clock.issue(t,i);
                ++counts[reads];
            }
            ++next;
            counts[peak_slots]=std::max(counts[peak_slots],Tick(live));
            counts[peak_leases]=std::max(counts[peak_leases],Tick(leases));
        }
    };
    for(auto [t,kind,id]:events) {
        while(clock.next()<=t) {
            const auto at=clock.next();
            const int owner=clock.event();
            if(owner<0) continue;
            account(at);
            assert(returned[owner]==NEVER);
            returned[owner]=at;
            deliver(owner,at);
            if(waiter[owner]>=0) deliver(waiter[owner],at);
            issue(at);
        }
        account(t);
        if(kind==2) {
            writes[id]=clock.writes(t);
            continue;
        }
        if(!kind) {
            int end=range_end[id+1];
            if(mode==2 && visible>=cuts[1]) {
                for(int i=visible;i<end;++i) {
                    ++counts[inspected];
                    int old=source(i);
                    if(old<0) continue;
                    assert(!root_to_pending.count(old));
                    tentative[i]={old,t,returned[old]==NEVER};
                    root_to_pending[old]=i;
                    ++refs[old];
                    ++counts[provisional];
                }
                counts[peak_pending]=std::max(counts[peak_pending],Tick(tentative.size()));
            }
            visible=end;
        } else {
            assert(remaining[id]==0 && next>=slab_end[id+1]);
            for(int i=slab_end[id];i<slab_end[id+1];++i) {
                int old=root[i];
                assert(old>=0 && refs[old]>0);
                --refs[old];
                if(old==i && refs[old]) {
                    ++counts[extended_roots];
                    counts[peak_pins]=std::max(counts[peak_pins],Tick(++pinned));
                }
                if(!refs[old]) {
                    if(old!=i) --pinned;
                    release_last(old,t);
                } else if(refs[old]==1 && root_to_pending.count(old)) {
                    reclaimable.emplace(slot[old],root_to_pending.at(old));
                }
            }
            --leases;
        }
        issue(t);
    }
    counts[bytes]=clock.bytes;
    if(!counts[expired]) counts[min_lag]=0;
    assert(clock.live==0 && clock.next()==NEVER && next==n && nh==nhits && ne==nevictions);
    assert(!leases && !live && !pinned && tentative.empty() && reclaimable.empty());
    for(int i=0;i<nh;++i) assert(witnesses[i][4]==returned[witnesses[i][2]-base]);
}
