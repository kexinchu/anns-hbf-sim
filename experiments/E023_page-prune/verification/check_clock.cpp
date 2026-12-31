// T065. Feed the independent T053 event heap in publication order. A GPU
// boundary is an observation to test, not a second implementation of gate.cpp.
#include "../../E020_return-path/verification/media.hpp"
extern "C" void verify(int ng, const int* batch, const int* end, const int* page,
        const uint16_t* refs, const uint8_t* width, const Tick* events, Tick* obs, Tick* stat) {
    constexpr int grain=524288;
    RefClock heap(page,width);
    std::vector<int> group(end[ng]),seen(ng/2),ack(ng);
    for(int g=0;g<ng;g++) {
        assert(end[g]<end[g+1] && end[g+1]-end[g]<=grain);
        std::fill(group.begin()+end[g],group.begin()+end[g+1],g);
    }
    Tick before=0;
    int credits=2,stop=0,next=0;
    auto blocked=[&]{return next<stop && next==end[group[next]] && !credits;};
    auto interval=[&](Tick time,int qd){
        Tick delta=time-before;
        assert(delta>=0 && qd<=QD);
        stat[0]+=delta;
        stat[1]+=(qd>0)*delta;
        stat[qd==QD?4:blocked()?2:3]+=delta;
        stat[5]+=delta*qd;
        before=time;
    };
    auto send=[&](Tick now){
        while(next<stop && heap.live<QD && !blocked()){
            int g=group[next];
            if(next==end[g]){
                obs[8*g]=now;
                --credits;
            }
            heap.issue(now,next++);
        }
        stat[6]=std::max<Tick>(stat[6],(2-credits)*grain);
        stat[7]=std::max<Tick>(stat[7],heap.live);
    };
    for(int j=0;j<ng*4;j++){
        Tick t=events[3*j],type=events[3*j+1];
        int g=events[3*j+2];
        while(heap.next()<=t){
            Tick time=heap.next();
            int id=heap.event();
            if(id<0) continue;
            interval(time,heap.live+1);
            int k=group[id];
            seen[batch[k]]++;ack[k]++;stat[8]++;
            obs[8*k+1]=time;
            obs[8*k+5]+=refs[id];
            send(time);
        }
        interval(t,heap.live);
        Tick* out=obs+8*g;
        if(type==0){
            assert(end[g]==stop);
            stop=end[g+1];send(t);
        } else if(type==3) {
            assert(ack[g]==end[g+1]-end[g]);
            out[2]=seen[batch[g]];out[3]=(2-credits)*grain;out[4]=heap.live;
            assert(credits<2);
            credits++;send(t);
        } else {
            assert(type==1 || type==2);
            out[5+type]=heap.writes(t);
        }
    }
    assert(credits==2 && next==end[ng] && next==stat[8] && heap.live==0);
    assert(heap.next()==NEVER && heap.bytes==heap.writes(before));
    stat[9]=heap.bytes;
}
