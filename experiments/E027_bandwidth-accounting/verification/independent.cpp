// T080. E020 verification heap (no production controller) with independent
// per-bank and per-channel availability clocks and an ACK area integral.
// A group may start when its batch has published and one lease is free.
#include "../../E020_return-path/verification/media.hpp"
extern "C" void inspect(int groups, int no_banks, Tick horizon, const int* end,
        const int* page, const uint8_t* width, const Tick* publish,
        const Tick* grant, Tick* issue, Tick* ready, Tick* stats, const Tick* score, Tick* overlap) {
    const int n=end[groups]; assert(n>0);
    std::vector<int> group(n);
    std::vector<Tick> bank(QD), channel(16);
    for(int g=0;g<groups;g++){
        assert(end[g+1]>end[g] && grant[g]>=publish[g]);
        std::fill(group.begin()+end[g],group.begin()+end[g+1],g);
    }
    int i=0,finished=0,rank=0;
    RefClock h(page,width);
    Tick last=0;
    auto charge=[&](Tick at){
        Tick dt=at-last;
        assert(dt>=0);
        stats[0]+=dt; // total wall
        stats[1]+=(h.live>0)*dt;
        stats[2]+=h.live*dt;
        if(h.live==QD)stats[3]+=dt;
        else {
            // Split at publication if a group is waiting on a slot.
            Tick blocked=i<n?std::max<Tick>(0,at-std::max(publish[group[i]],last)):0;
            stats[4]+=blocked;
            stats[5]+=dt-blocked;
        }
        last=at;
    };
    auto post=[&](Tick at){
        while(i<n&&h.live<QD&&grant[group[i]]<=at){
            const int g=group[i],unit=page[i]%QD;
            if(i==end[g])issue[g]=at;
            Tick wait=no_banks?0:std::max<Tick>(0,bank[unit]-at);
            stats[6]+=wait;
            stats[7]+=h.read_time;
            stats[12]+=wait>0;
            bank[unit]=at+wait+h.read_time;
            if(no_banks){
                h.live++;
                h.sense.push_back({at+h.read_time,i});
            }else h.issue(at,i);
            ++i;
        }
    };
    while(finished<n){
        Tick when=i<n&&h.live<QD?grant[group[i]]:NEVER;
        if(when<h.next()){
            charge(when);
            post(when);
            continue;
        }
        Tick t=h.next();
        assert(t<NEVER);
        if(!h.sense.empty()&&h.sense.front().t==t){
            int id=h.sense.front().id,link=page[id]%16;
            Tick wait=std::max<Tick>(0,channel[link]-t),transmit=16000*width[id];
            stats[8]+=wait;
            stats[9]+=transmit;
            channel[link]=t+wait+transmit;
            if(no_banks){
                h.sense.pop_front();
                h.accept(t,QD+link,id);
            }else assert(h.event()==-1);
        }else if(!h.tx.empty()&&std::get<0>(h.tx.top())==t){
            int id=std::get<2>(h.tx.top());
            stats[10]+=std::max<Tick>(0,h.finish-t);
            stats[11]+=1024*width[id];
            if(horizon){
                Tick a=std::max(h.finish,t),b=a+1024*width[id];
                while(rank<groups && score[rank*2+1]<=a)++rank;
                for(int r=rank;r<groups && score[2*r]<b;r++)
                    overlap[r]+=std::min(b,score[2*r+1])-std::max(a,score[2*r]);
            }
            assert(h.event()==-1);
        }else{
            charge(t);
            int id=h.event();assert(id>=0);
            ready[group[id]]=t;
            ++finished;
            post(t);
        }
    }
    if(horizon)charge(horizon);
    assert(h.live==0&&h.next()==NEVER&&n==i&&h.bytes==stats[11]);
    assert(stats[2]==stats[6]+stats[7]+stats[8]+stats[9]+stats[10]+stats[11]);
    assert(stats[3]+stats[4]+stats[5]==stats[0]);
}
