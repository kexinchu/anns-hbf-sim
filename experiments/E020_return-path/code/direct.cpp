// Returned pages enter a finite ingress FIFO. The score server is a fluid
// aggregate of a fixed fraction of SMs, or a separate diagnostic accelerator.
// Front and finalization share the remaining SMs. One time tick = 1/3000 ns.
#include "variable.hpp"
#include <cmath>
#include <vector>
#include <deque>
#include <algorithm>
#include <cassert>
namespace {
using T=int64_t;
constexpr double hz=3e9;
constexpr int qd=20000,shift=21;
T tick(double ms){return llround(ms*hz);}
struct Batch {
    int row,offset,n,total,base,sent=0,acked=0,computed=0,served=0;
    T admission=0,front=0,pub=0,first=-1,first_ack=-1,last_ack=-1,ready=0,tail=0,ret=0;
    T work=0,wait=0,front_cost,tail_cost;
    double cost;
};
struct Scored {T end; int k,length,pairs;};
}
extern "C" int direct(int nb,int capacity,int readout_us,int fee_ps,const double* meta,
    const double* unused3,const int* pages,const int* pairs,const uint8_t* lanes,double* log,double* stats){
    Controller io(readout_us);
    std::vector<Batch> a(nb);
    std::deque<Scored> pending;
    std::deque<int> ready;
    int issued=0,published=0,finished=0,next=0,live=0,held=0,high=0,maxqd=0,total=0;
    T total_bytes=0,now=0,tail=0,service=0,last=0,active=0,sat=0,blocked=0,starved=0,control=0;
    double depth=0;
    for(int i=0;i<nb;i++){
        auto& b=a[i];auto m=meta+i*10;
        b.row=m[0];b.n=m[1];b.total=m[2];b.offset=m[3];
        b.base=total;total+=b.n;
        b.front_cost=tick(m[4]);b.tail_cost=tick(m[5]);b.cost=m[6]*hz/b.total;
        assert(b.front_cost>0 && b.tail_cost>0 && b.cost>0 && b.n<(1<<shift));
    }
    auto room=[&](){auto& b=a[next];return held+lanes[b.base+b.sent]<=capacity;};
    auto account=[&](T t){
        T dt=t-last;assert(dt>=0);last=t;
        depth+=live*double(dt);
        if(live)active+=dt;
        if(live==qd)sat+=dt;
        else if(next<published && !room())blocked+=dt;
        else starved+=dt;
    };
    auto fill=[&](){
        while(next<published && live<qd && room()){
            auto& b=a[next];int j=b.sent++;int len=lanes[b.base+j];
            if(b.first<0)b.first=now;
            io.submit(now,pages[b.offset+j],(next<<shift)|j,len);
            if(b.sent==b.n)++next;
            ++live;held+=len;total_bytes+=len*1024;
        }
        high=std::max(held,high);maxqd=std::max(maxqd,live);
    };
    // Published batches can overlap, but page issue and completed-page
    // consumption are both FIFO. Only the last consumed page enables merge.
    auto advance=[&](T until,bool stop){
        for(;;){
            T recv=io.next_time(),score=pending.empty()?INT64_MAX:pending.front().end;
            T t=std::min(recv,score);
            if(t==INT64_MAX || t>until)break;
            if(recv<=score){
                T tag=io.step();
                if(tag<0)continue;
                account(t);now=t;--live;
                int k=tag>>shift,j=tag&((1<<shift)-1);
                auto& b=a[k];int idx=b.base+j;
                if(!b.acked)b.first_ack=t;
                ++b.acked;b.last_ack=t;
                const int cnt=pairs[idx];assert(cnt>0);
                // Cumulative rounding, <1 tick error per batch in total work.
                b.served+=cnt;
                T dt=llround(b.cost*b.served)-b.work;
                assert(dt>0);
                b.work+=dt;service+=dt;
                tail=std::max(t,tail)+dt+3LL*fee_ps; // Optional residual dispatch, three ticks per ps.
                pending.push_back({tail,k,lanes[idx],cnt});
            }else{
                account(t);now=t;
                auto x=pending.front();pending.pop_front();
                held-=x.length;assert(held>=0);
                auto& b=a[x.k];
                if(++b.computed==b.n){
                    assert(b.acked==b.n && b.served==b.total);
                    b.ready=now;ready.push_back(x.k);
                }
            }
            fill();
            if(stop && !ready.empty())return;
        }
        assert(until>=now && until<INT64_MAX);
        account(until);now=until;
    };
    while(finished<nb){
        if(ready.empty() && issued<std::min(nb,finished+2)){
            auto& b=a[issued++];assert(b.admission<=now);
            b.front=now;control+=b.front_cost;advance(now+b.front_cost,false);
            b.pub=now;++published;fill();
            continue;
        }
        T t=now;
        if(ready.empty())advance(INT64_MAX,true);
        int k=ready.front();ready.pop_front();auto& b=a[k];
        b.wait=now-t;b.tail=now;
        control+=b.tail_cost;advance(now+b.tail_cost,false);
        b.ret=now;
        if(finished+2<nb)a[finished+2].admission=now;
        ++finished;
    }
    assert(!live && !held && io.next_time()==INT64_MAX && pending.empty());
    assert(io.busy(now)==total_bytes && now>=service && now>=control);
    for(int k=0;k<nb;k++){
        auto& b=a[k];
        double r[]={double(b.row),b.admission/hz,b.front/hz,b.pub/hz,b.first/hz,b.first_ack/hz,
            b.last_ack/hz,b.ready/hz,b.tail/hz,b.ret/hz,b.wait/hz,b.work/hz,
            double(b.computed),double(b.served),b.front_cost/hz,b.tail_cost/hz};
        std::copy(r,r+16,log+k*16);
    }
    double r[]={now/hz,active/hz,blocked/hz,starved/hz,sat/hz,depth/hz,
               double(high),double(maxqd),double(total),io.busy(now)/hz};
    std::copy(r,r+10,stats);
    return nb;
}
