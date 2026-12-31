// Drive E020's independent bank/channel/sink heap with GPU publication and scoring events.
// The publication quantum and 524288-page landing leases have separate boundaries.
#include "../../E020_return-path/verification/media.hpp"

extern "C" void check_prefix(int ranges, const int* range_ends,
                             int slabs, const int* slab_ends, const int* slab_batch,
                             const int* pages, const int* references, const unsigned char* width,
                             int nevents, const Tick* events, Tick* segment, Tick* score,
                             Tick* summary, Tick* front) {
    constexpr int grain = 524288;
    RefClock media(pages,width);
    const int n = slab_ends[slabs];
    assert(ranges>0 && range_ends[0]==0 && range_ends[ranges]==n && slab_ends[0]==0);
    std::vector<int> which_slab(n), which_segment(n), received(slabs), batch_received(slabs);
    for(int i=0;i<slabs;++i){
        assert(0<slab_ends[i+1]-slab_ends[i] && slab_ends[i+1]-slab_ends[i]<=grain);
        std::fill(which_slab.begin()+slab_ends[i],which_slab.begin()+slab_ends[i+1],i);
    }
    for(int i=0;i<ranges;++i){
        assert(range_ends[i]<range_ends[i+1]);
        std::fill(which_segment.begin()+range_ends[i],which_segment.begin()+range_ends[i+1],i);
    }
    int published=0, limit=0, sent=0, completed=0, leases=0;
    Tick now=0;
    auto blocked=[&](){
        return sent<limit && leases==2 && slab_ends[which_slab[sent]]==sent;
    };
    auto account=[&](Tick t,int active){
        assert(t>=now && active>=0 && active<=QD);
        Tick dt=t-now;
        summary[0]+=dt;
        if(active)summary[1]+=dt;
        summary[active==QD?4:blocked()?2:3]+=dt;
        summary[5]+=dt*active;
        now=t;
    };
    auto send=[&](Tick t){
        while(sent<limit && !blocked() && media.live<QD){
            int s=which_slab[sent], r=which_segment[sent];
            assert(r<published && segment[6*r+4]<=t);
            if(sent==slab_ends[s]){score[8*s]=t; ++leases;}
            if(sent==range_ends[r]) segment[6*r]=t;
            segment[6*r+1]=t;
            media.issue(t,sent++);
        }
        summary[6]=std::max(summary[6],Tick(leases)*grain);
        summary[7]=std::max(summary[7],Tick(media.live));
    };
    for(int e=0;e<nevents;++e){
        Tick t=events[e*3];
        int kind=int(events[e*3+1]), id=int(events[e*3+2]);
        while(media.next()<=t){
            Tick at=media.next();
            int p=media.event();
            if(p<0)continue;
            account(at,media.live+1);
            int s=which_slab[p],r=which_segment[p];
            ++completed;
            if(!segment[6*r+5]) segment[6*r+2]=at;
            segment[6*r+3]=at;
            ++segment[6*r+5];
            ++received[s]; ++batch_received[slab_batch[s]];
            score[8*s+1]=at;
            score[8*s+5]+=references[p];
            send(at);
        }
        account(t,media.live);
        if(kind==0){
            assert(id==published && limit==range_ends[id]);
            segment[6*id+4]=t;
            limit=range_ends[++published];
            send(t);
        }else if(kind==3){
            assert(id>=0 && id<slabs && received[id]==slab_ends[id+1]-slab_ends[id] && leases>0);
            score[8*id+2]=batch_received[slab_batch[id]];
            score[8*id+3]=leases*grain;score[8*id+4]=media.live;
            --leases;
            send(t);
        }else if(kind==1 || kind==2){
            score[8*id+5+kind]=media.writes(t);
        }else{
            assert(kind==4 || kind==5);
            front[2*id+kind-4]=media.writes(t);
        }
    }
    assert(published==ranges && sent==n && completed==n && media.live==0 && leases==0);
    assert(media.next()==NEVER && media.bytes==media.writes(now));
    summary[8]=completed;summary[9]=media.bytes;
}
