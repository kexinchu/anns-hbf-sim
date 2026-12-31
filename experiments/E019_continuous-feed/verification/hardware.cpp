// Independent E019 reviewer clock. Given the archived GPU publication and
// release times, replay physical pages with a binary heap and explicit queues.
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <queue>
#include <vector>
#include <cassert>
using Tick=int64_t;
struct Event{
    Tick at;
    int type, serial, index;
    bool operator<(const Event& e)const{
        if(at!=e.at) return at>e.at;
        if(type!=e.type) return type>e.type;
        return serial>e.serial;
    }
};
extern "C" void physical(int batches,int grain,int capacity,int test,
    const int *batch_off,const int *group_off,const int *phys,const int *ref,
    int nmoves,const Tick *moves,Tick *per_group,Tick *result,int *permutation){
    // 0 fixed, 1 arriving, 10/11 with drain and 11/21 with whole-grain allocation.
    bool arrival=test==1, drain=test/10==1, reserve=test==11||test==21;
    std::vector<std::deque<int>> resources(20016);
    std::priority_queue<Event> heap;
    std::vector<int> returned(batches);
    int active=0, held=0, next=0, end=0, batch=0, seq=0;
    Tick stamp=0,write_end=0,writes=0;
    auto add=[&](int kind,Tick at,int unit,int index){
        auto &q=resources[unit];
        q.push_back(index);
        if(q.size()==1) heap.push({at+(kind==0?60000000:64000),kind,seq++,unit});
    };
    int next_boundary=0;
    auto need=[&](){return reserve ? (next==next_boundary ? grain : 0) : 1;};
    auto refill=[&](){
        while(next<end && active<20000 && held+need()<=capacity){
            if(drain && next==next_boundary && active) break;
            held+=need();
            if(next==batch_off[batch+1]) ++batch;
            if(next==next_boundary) next_boundary=std::min(next+grain,batch_off[batch+1]);
            if(next==batch_off[batch]) per_group[8*group_off[batch]]=stamp;
            add(0,stamp,phys[next]%20000,next);
            ++next; ++active;
        }
        result[6]=std::max<Tick>(result[6],held);
        result[7]=std::max<Tick>(result[7],active);
    };
    auto advance=[&](Tick t){
        Tick dt=t-stamp;
        assert(dt>=0);
        stamp=t;
        result[0]+=dt;
        if(active)result[1]+=dt;
        if(active==20000)result[4]+=dt;
        else if(next<end && held+need()>capacity)result[2]+=dt;
        else result[3]+=dt;
        result[5]+=active*dt;
    };
    for(int j=0;j<nmoves;j++){
        auto p=moves+j*5;
        while(!heap.empty() && heap.top().at<=p[0]){
            Event e=heap.top();heap.pop();
            if(e.type==2){
                advance(e.at);
                int id=e.index;
                int k=std::upper_bound(batch_off,batch_off+batches+1,id)-batch_off-1;
                int inbatch=id-batch_off[k];
                int piece=group_off[k]+(arrival?returned[k]:inbatch)/grain;
                Tick *dst=per_group+8*piece;
                dst[1]=stamp; // last observed completion in this group
                dst[7]+=ref[id];
                if(permutation) permutation[batch_off[k]+returned[k]]=inbatch;
                ++returned[k]; ++result[8]; --active;
                refill();
            }else{
                auto &q=resources[e.index];int idx=q.front();q.pop_front();
                if(!q.empty()) heap.push({e.at+(e.type==0?60000000:64000),e.type,seq++,e.index});
                if(e.type==0) add(1,e.at,20000+phys[idx]%16,idx);
                else{
                    write_end=std::max(e.at,write_end)+4096;
                    ++writes;
                    heap.push({write_end,2,seq++,idx});
                }
            }
        }
        advance(p[0]);
        int what=p[1],k=p[2],g=p[3];
        Tick *dst=per_group+8*g;
        if(what==0){
            assert(end==batch_off[k]);
            end=batch_off[k+1];refill();
        }else if(what==3){
            dst[2]=returned[k];dst[3]=held;dst[4]=active;
            held-=reserve?grain:p[4];assert(held>=0);refill();
        }else{
            dst[4+what]=writes*4096-std::max<Tick>(0,write_end-stamp);
        }
    }
    assert(heap.empty() && !held && !active && end==batch_off[batches]);
    result[9]=writes*4096;
}
