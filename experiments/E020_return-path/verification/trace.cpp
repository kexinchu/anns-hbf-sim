// External stimuli are forward GPU publications and, for buffered scoring,
// interval boundaries and releases. All other state is generated locally.
#include "media.hpp"
#include <cmath>
struct Integrals {
    Tick *s,now=0;
    RefClock &io;
    void step(Tick end,bool cap){
        Tick dt=end-now;
        assert(dt>=0);now=end;
        s[0]+=dt;
        if(io.live>0)s[1]+=dt;
        s[io.live==QD?4:cap?2:3]+=dt;
        s[5]+=dt*io.live;
    }
    void start(int used){
        s[6]=std::max<Tick>(s[6],used);
        s[7]=std::max<Tick>(s[7],io.live);
    }
    void done(int count){
        assert(io.live==0&&io.next()==NEVER&&io.writes(now)==io.bytes);
        s[8]=count;s[9]=io.bytes;
    }
};
extern "C" void stream_trace(int nb,int capacity,int extra,const int *off,const int *page,
  const unsigned char *lane,const int *pairs,const Tick *publish,const double *service_ms,
  Tick wall,Tick *observed,Tick *totals,int fee_ps){
    // Model the consumer as a single active job plus a FIFO of waiting
    // arrivals. The full device duration is rounded only at a pair boundary.
    std::vector<int> owner(off[nb]),work(nb);
    std::vector<double> rate(nb);
    for(int k=0;k<nb;++k){
        int demand=0;
        for(int i=off[k];i<off[k+1];++i){owner[i]=k;demand+=pairs[i];}
        rate[k]=service_ms[k]*3e9/demand;
    }
    RefClock io(page,lane,extra);
    Integrals acc{totals,0,io};
    // Hardware-only port sweep uses no archived callbacks. A 1-tick front
    // and tail never overlap when one pair alone takes >=1,500 ticks.
    std::vector<Tick> sentinel(nb,NEVER);
    sentinel[0]=1;sentinel[1]=2;
    int finished=0;
    const Tick *release=publish?publish:sentinel.data();
    std::deque<int> consumers;
    int cursor=0,limit=0,held=0,acked=0,complete=0,available=0;
    Tick due=NEVER;
    auto charge=[&](Tick t){
        if(consumers.empty()){due=NEVER;return;}
        int id=consumers.front(),k=owner[id];
        Tick *x=observed+8*k;
        work[k]+=pairs[id];
        Tick done=std::llround(work[k]*rate[k]);
        assert(done>x[4]);
        due=t+done-x[4]+3*Tick(fee_ps);x[4]=done;
    };
    while(complete<off[nb]){
        Tick t=std::min({io.next(),due,available<nb?release[available]:NEVER});
        assert(t<NEVER);
        acc.step(t,cursor<limit&&held+io.width(cursor)>capacity);
        // All sense/link completions precede all acknowledgements, followed
        // by the score server and then a possible new publication.
        while(io.next()==t){
            int id=io.event();if(id<0)continue;
            Tick *x=observed+8*owner[id];
            if(!x[1])x[1]=t;
            x[2]=t;
            consumers.push_back(id);++acked;
            if(consumers.size()==1)charge(t);
        }
        if(due==t){
            int id=consumers.front();consumers.pop_front();
            held-=io.width(id);assert(held>=0);++complete;
            Tick *x=observed+8*owner[id];x[3]=t;++x[5];x[6]+=pairs[id];
            if(!publish && x[5]==off[owner[id]+1]-off[owner[id]]){
                if(2+finished<nb)sentinel[2+finished]=t+2;
                ++finished;wall=t+1;
            }
            charge(t);
        }
        if(available<nb&&release[available]==t)limit=off[++available];
        while(cursor<limit&&io.live<QD&&held+io.width(cursor)<=capacity){
            Tick *x=observed+8*owner[cursor];
            if(!x[0])x[0]=t;
            ++x[7];held+=io.width(cursor);io.issue(t,cursor++);
        }
        acc.start(held);
    }
    assert(!held&&acked==cursor&&cursor==off[nb]&&consumers.empty());
    acc.step(wall,false);acc.done(cursor);
}

extern "C" void buffer_trace(int nb,int group,int extra,const int *off,const int *page,
 const unsigned char *lane,const int *ref,int count,const Tick *moves,Tick *out,Tick *totals){
    // B64 has two segments in every batch. Reserve even the short tail in full.
    const int capacity=2*group;
    std::vector<int> label(off[nb]);
    for(int k=0;k<nb;k++){
        int n=off[k+1]-off[k];assert(n>group&&n<=2*group);
        for(int j=0;j<n;++j)label[off[k]+j]=2*k+(j>=group);
    }
    RefClock io(page,lane,extra);
    Integrals acc{totals,0,io};
    std::vector<int> returned(nb);
    int cursor=0,limit=0,segments=0,active=0;
    auto full=[&](){return cursor<limit&&label[cursor]==segments&&active==capacity;};
    auto issue=[&](){
        while(cursor<limit&&io.live<QD&&!full()){
            if(label[cursor]==segments){
                out[8*segments]=acc.now;
                ++segments;active+=group;
            }
            io.issue(acc.now,cursor++);
        }
        acc.start(active);
    };
    for(int u=0;u<count;u++){
        const auto *v=moves+3*u;int g=v[2];
        while(io.next()<=v[0]){
            Tick now=io.next();int id=io.event();
            if(id<0)continue;
            // The ACK has just reduced occupancy. Attribute the preceding
            // interval to the depth immediately before the ACK.
            ++io.live;acc.step(now,full());--io.live;
            int j=label[id];++returned[j/2];
            out[8*j+1]=now;out[8*j+5]+=ref[id];
            issue();
        }
        acc.step(v[0],full());
        Tick *x=out+8*g;
        if(v[1]==0){
            assert(g%2==0&&limit==off[g/2]);
            limit=off[g/2+1];issue();
        }else if(v[1]==3){
            x[2]=returned[g/2];x[3]=active;x[4]=io.live;
            active-=group;assert(active>=0);issue();
        }else x[v[1]+5]=io.writes(v[0]);
    }
    assert(!active&&segments==2*nb&&cursor==off[nb]);
    acc.done(cursor);
}
