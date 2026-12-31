// Cross-batch receiver for the E032 read-only OCP bank-FIFO scheduler.
#include <set>
#include <unordered_map>
#include "../../E032_ocp-bank-submit/code/bank_clock.cpp"

namespace {
struct Hit {
    T consumer, parent, root, lookup, root_ack, root_release, parent_release, consumer_release;
};
struct Extra {
    T examined=0, tentative=0, committed=0, revoked=0, peak_physical=0;
    T peak_tentative=0, evicted_roots=0, evicted_slot_ticks=0;
    T committed_inflight=0, committed_resident=0;
};
struct Eviction { T consumer,parent,root,lookup,root_ack,root_release,evicted; };
static_assert(sizeof(Extra)==10*sizeof(T) && sizeof(Eviction)==7*sizeof(T));
thread_local Extra extra;
thread_local std::vector<Eviction> evictions;
struct Usage {
    T reads, inflight, resident, wire_bytes, avoided_bytes;
    T roots_held, extra_slot_ticks, longest_hold, pass_peak_pins, physical_slot_ticks;
};
static_assert(sizeof(Hit)==8*sizeof(T) && sizeof(Usage)==10*sizeof(T));

constexpr int tag_mask=(1<<bits)-1;
unsigned page_key(CommandAddress cmd){
    return (cmd.local64/64)*16u + (cmd.channel_width & 15u);
}
bool covers(CommandAddress source,CommandAddress request){
    unsigned src_start=source.local64%64,req_start=request.local64%64;
    return src_start<=req_start &&
           src_start+(source.channel_width>>4)*16>=req_start+(request.channel_width>>4)*16;
}

struct BindingGroup {
    // The flat position in a scoring slab is logical. On a hit it reads the
    // physical page of the previous request; no new 4KiB payload is allocated.
    std::vector<int> slots;
    T released=-1;
};
struct Waiter { int tag, witness; };
struct Slot {
    int root=-1, readers=0;
    T issue=0, ack=-1, owner_release=-1;
    std::vector<Waiter> waiters;
    std::vector<int> tentative_tags;
};
struct Latest { int tag, slot; };
struct Tentative { int parent,slot; T at; bool inflight; };

class Receiver {
    const int mode;
    const int grain, capacity, max_hits;
    const CommandAddress* wire;
    Usage* usage;
    Hit* hits;
    std::vector<int> offsets,lengths;
    std::vector<std::vector<BindingGroup>> groups;
    std::vector<Slot> physical;
    std::vector<int> free_slots;
    std::unordered_map<unsigned,Latest> latest;
    std::unordered_map<int,Tentative> tentative;
    // Only slots held exclusively by unpublished-to-the-consumer (tentative)
    // references are reclaimable. Smallest slot ID gives deterministic pressure handling.
    std::set<int> reclaimable;
    int witnesses=0,pinned=0,peak_pinned=0;

    int absolute(int tag) const { return offsets[tag>>bits]+(tag&tag_mask); }
    BindingGroup& group(int tag){ return groups[tag>>bits][(tag&tag_mask)/grain]; }
    T release_at(T index) const {
        auto it=std::upper_bound(offsets.begin(),offsets.end(),index);
        int batch=int(it-offsets.begin())-1;
        assert(batch>=0 && index<offsets[batch]+lengths[batch]);
        return groups[batch][(index-offsets[batch])/grain].released;
    }
    void bind(int tag,int slot,int offset){
        auto& entries=group(tag).slots;
        assert(tag>=0 && absolute(tag)==offset && entries.size()==unsigned((tag&tag_mask)%grain));
        if(entries.empty()) entries.reserve(std::min(grain,lengths[tag>>bits]-(tag&tag_mask)));
        entries.push_back(slot);
        if(mode) latest[page_key(wire[offset])]={tag,slot};
    }
    void free_slot(int id,T at){
        Slot& s=physical[id];
        assert(s.readers==0 && s.tentative_tags.empty() && s.ack>=0 && s.owner_release>=0);
        auto& owner=usage[s.root>>bits];
        owner.physical_slot_ticks+=at-s.issue;
        if(mode){
            auto it=latest.find(page_key(wire[absolute(s.root)]));
            if(it!=latest.end() && it->second.slot==id) latest.erase(it);
        }
        free_slots.push_back(id);
    }
    void finish_hold(Slot& s,T at){
        --pinned;
        assert(pinned>=0 && at>=s.owner_release);
        const T extension=at-s.owner_release;
        auto& owner=usage[s.root>>bits];
        owner.extra_slot_ticks+=extension;
        owner.longest_hold=std::max(owner.longest_hold,extension);
    }
    void reclaim(T at){
        // A miss already owns a logical destination credit. If there is no
        // unused physical page, at least one source has ONLY tentative readers.
        assert(!reclaimable.empty());
        int id=*reclaimable.begin();
        reclaimable.erase(reclaimable.begin());
        Slot& s=physical[id];
        assert(!s.readers && !s.tentative_tags.empty());
        for(int tag:s.tentative_tags){
            const Tentative request=tentative.at(tag);
            assert(request.slot==id);
            evictions.push_back({absolute(tag),absolute(request.parent),absolute(s.root),
                                 request.at,s.ack,s.owner_release,at});
            tentative.erase(tag);
            ++extra.revoked;
        }
        s.tentative_tags.clear();
        ++extra.evicted_roots;
        extra.evicted_slot_ticks+=at-s.owner_release;
        finish_hold(s,at);
        free_slot(id,at);
    }
public:
    Receiver(int policy,int score_grain,int cap,int batches,const double* meta,
             const CommandAddress* commands,Usage* u,Hit* h,int limit)
        :mode(policy),grain(score_grain),capacity(cap),max_hits(limit),
         wire(commands),usage(u),hits(h),groups(batches){
        physical.reserve(capacity);
        for(int k=0;k<batches;++k){
            lengths.push_back(int(meta[k*10+1]));
            offsets.push_back(int(meta[k*10+3]));
            groups[k].resize((lengths[k]+grain-1)/grain);
            usage[k]={};
        }
    }
    int prior_source(int tag,int offset) const {
        if(!mode || tag>>bits==0) return -1;
        auto entry=latest.find(page_key(wire[offset]));
        if(entry==latest.end() || (entry->second.tag>>bits)+1!=(tag>>bits)) return -1;
        const int slot=entry->second.slot;
        const Slot& s=physical[slot];
        assert((s.readers>0 || !s.tentative_tags.empty()) && page_key(wire[absolute(s.root)])==entry->first);
        return covers(wire[absolute(s.root)],wire[offset]) ? slot : -1;
    }
    void publish(int batch,int begin,int end,int offset,T at){
        if(mode!=2 || !batch) return;
        for(int i=begin;i<end;++i){
            const int tag=(batch<<bits)|i, index=offset+i;
            ++extra.examined;
            int id=prior_source(tag,index);
            if(id<0) continue;
            Slot& s=physical[id];
            const int parent=latest.at(page_key(wire[index])).tag;
            const bool ok=tentative.emplace(tag,Tentative{parent,id,at,s.ack<0}).second;
            assert(ok);
            s.tentative_tags.push_back(tag);
            ++extra.tentative;
            extra.peak_tentative=std::max(extra.peak_tentative,T(tentative.size()));
        }
    }
    int lookup(int tag,int offset) const {
        if(mode==2){
            const auto it=tentative.find(tag);
            if(it!=tentative.end()) return it->second.slot;
        }
        return prior_source(tag,offset);
    }
    void miss(int tag,int offset,T at){
        if(free_slots.empty() && int(physical.size())==capacity) reclaim(at);
        int id;
        if(free_slots.empty()){
            assert(int(physical.size())<capacity);
            id=int(physical.size());
            physical.emplace_back();
        }else{
            id=free_slots.back();
            free_slots.pop_back();
        }
        Slot& s=physical[id];
        assert(!s.readers && s.waiters.empty() && s.tentative_tags.empty());
        extra.peak_physical=std::max(extra.peak_physical,T(physical.size()-free_slots.size()));
        s.root=tag; s.readers=1; s.issue=at; s.ack=-1; s.owner_release=-1;
        bind(tag,id,offset);
        auto& u=usage[tag>>bits];
        ++u.reads;
        u.wire_bytes+=(wire[offset].channel_width>>4)*1024;
    }
    template<class Deliver>
    void share(int id,int tag,int offset,T at,Deliver deliver){
        Slot& s=physical[id];
        int parent=latest.at(page_key(wire[offset])).tag;
        T lookup_time=at;
        bool inflight=s.ack<0;
        if(mode==2){
            auto it=tentative.find(tag);
            if(it!=tentative.end()){
                assert(it->second.slot==id);
                parent=it->second.parent;
                lookup_time=it->second.at;
                inflight=it->second.inflight;
                tentative.erase(it);
                auto& pending=s.tentative_tags;
                auto found=std::find(pending.begin(),pending.end(),tag);
                assert(found!=pending.end());
                pending.erase(found);
                // A committed logical reservation now permanently backs this data.
                if(!s.readers) reclaimable.erase(id);
                ++extra.committed;
                if(inflight) ++extra.committed_inflight; else ++extra.committed_resident;
            }
        }
        assert(witnesses<max_hits);
        const int i=witnesses++;
        hits[i]={offset,absolute(parent),absolute(s.root),lookup_time,s.ack,-1,-1,-1};
        ++s.readers;
        bind(tag,id,offset);
        auto& u=usage[tag>>bits];
        if(inflight) ++u.inflight; else ++u.resident;
        u.avoided_bytes+=(wire[offset].channel_width>>4)*1024;
        if(s.ack<0){
            s.waiters.push_back({tag,i});
        }else{
            deliver(tag,at);
        }
    }
    template<class Deliver>
    void ack(int tag,T at,Deliver deliver){
        const int id=group(tag).slots[(tag&tag_mask)%grain];
        Slot& s=physical[id];
        assert(s.root==tag && s.ack<0 && s.readers>0);
        s.ack=at;
        deliver(tag,at);
        for(const Waiter& w:s.waiters){
            hits[w.witness].root_ack=at;
            deliver(w.tag,at);
        }
        s.waiters.clear();
    }
    void release(int batch,int slab,T at){
        auto& g=groups[batch][slab];
        assert(g.released<0);
        g.released=at;
        const int begin=slab*grain;
        assert(int(g.slots.size())==std::min(grain,lengths[batch]-begin));
        int index=begin;
        for(int id:g.slots){
            const int tag=(batch<<bits)|index++;
            Slot& s=physical[id];
            assert(s.ack>=0 && s.readers>0 && s.waiters.empty());
            auto& owner=usage[s.root>>bits];
            --s.readers;
            if(tag==s.root){
                assert(s.owner_release<0);
                s.owner_release=at;
                if(s.readers || !s.tentative_tags.empty()){
                    ++owner.roots_held;
                    peak_pinned=std::max(peak_pinned,++pinned);
                }
            }
            if(s.readers==0){
                assert(s.owner_release>=0);
                if(!s.tentative_tags.empty()){
                    reclaimable.insert(id);
                }else{
                    if(tag!=s.root) finish_hold(s,at);
                    free_slot(id,at);
                }
            }
        }
        std::vector<int>().swap(g.slots);
    }
    void finish(){
        assert(pinned==0 && free_slots.size()==physical.size() && latest.empty());
        assert(reclaimable.empty() && tentative.empty() && extra.committed+extra.revoked==extra.tentative);
        for(size_t k=0;k<groups.size();++k) usage[k].pass_peak_pins=peak_pinned;
        for(int i=0;i<witnesses;++i){
            auto& h=hits[i];
            h.root_release=release_at(h.root);
            h.parent_release=release_at(h.parent);
            h.consumer_release=release_at(h.consumer);
            assert(h.root_ack>=0 && h.root_ack<=h.root_release &&
                   std::max(h.lookup,h.root_ack)<=h.consumer_release);
        }
    }
};
} // namespace

extern "C" int reuse_segmented(int nb,int grain,int cap,int window,int enabled,const double* meta,
    const double* work,const CommandAddress* commands,const int* refs,const uint8_t* widths,
    double* log,double* stats,const int* gate_offsets,const int* ends,const T* delays,
    T* seen,T* score_rx,T* front_rx,BankStats* banks,Usage* usage,Hit* hits,int max_hits){
    assert(enabled>=0 && enabled<=2);
    extra={}; evictions.clear();
    Receiver receiver(enabled,grain,cap,nb,meta,commands,usage,hits,max_hits);
    for(int k=0;k<nb;++k) banks[k]={INT64_MAX,0,0,-1};
    auto issue=[&](Controller& io,T at,int offset,int logical,int tag){
        const auto cmd=commands[offset];
        assert(hbf32::valid(cmd.local64,cmd.channel_width));
        const auto address=hbf32::decode(cmd.local64,cmd.channel_width);
        assert(address.width==widths[logical]);
        const unsigned bank=hbf32::bank_id(address);
        const T start=std::max(at,met.bank[bank]);
        auto& b=banks[tag>>bits];
        b.earliest_sense=std::min(b.earliest_sense,start);
        b.wait+=start-at; b.queued+=start>at;
        io.submit(at,bank,tag,address.width);
        return int(address.width);
    };
    auto first_receive=[&](int k,T at){banks[k].first_receive=at;};
    assert(!met.flat);
    int n=run_segmented(nb,grain,cap,window,meta,work,refs,log,stats,
                        gate_offsets,ends,delays,seen,score_rx,front_rx,issue,first_receive,receiver);
    receiver.finish();
    return n;
}

extern "C" void reuse_extra(Extra* copy){ *copy=extra; }
extern "C" void reuse_read_evictions(Eviction* output){
    std::copy(evictions.begin(),evictions.end(),output);
}
