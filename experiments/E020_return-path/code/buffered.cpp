// One controller per pass, one non-preemptive GPU, W=2. All times in 1/3000 ns.
#include "variable.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <vector>
using T = int64_t;
static constexpr double hz=3e9;
static constexpr int qd=20000, bits=21;
static T tt(double ms){return llround(hz*ms);}
struct Group {
    int left=0,records=0;
    T ready=0;
};
struct Batch {
    int row,n,records,offset,refs,issued=0,returned=0,queued=0,scored=0;
    T admit=0,front=0,publish=0,first=-1,last=-1;
    std::vector<Group> groups;
};
extern "C" int buffered(int nb, int grain, int cap, int policy, const double* meta,
    const double *work,const int *pages,const int *refs,const uint8_t *lanes,double *log,double *stats){
    // Ordered 2 GiB groups, whole-group reservation, no media barrier.
    constexpr bool arrival=false, barrier=false, reserve=true;
    Controller io(policy); // Extra readout time per physical sense, in us.
    T payload=0;
    std::vector<Batch> a(nb);
    std::deque<std::pair<int,int>> ready;
    int total=0,maxqd=0,peak=0,issue=0,live=0,used=0,published=0,finished=0;
    int64_t received=0;
    for(int k=0;k<nb;k++){
        auto& b=a[k];auto m=meta+k*10;
        b.row=m[0];b.n=m[1];b.records=m[2];b.offset=m[3];b.refs=total;total+=b.n;
        assert(b.n<(1<<bits) && b.n>0);
        for(int i=0;i<b.n;i+=grain)b.groups.push_back({std::min(grain,b.n-i)});
    }
    // A submitted page owns one slot through the GPU's last read and merge.
    T last=0,saturated=0,starved=0,blocked=0,active=0,now=0;
    double depth=0;
    auto credits=[&](){
        return reserve ? (a[issue].issued % grain==0 ? grain : 0) : 1;
    };
    auto account=[&](T t){
        T dt=t-last; last=t;
        depth+=live*double(dt);
        if(live)active+=dt;
        if(live==qd)saturated+=dt;
        else if(issue<published && used+credits()>cap)blocked+=dt;
        else starved+=dt;
    };
    auto fill=[&](T t){
        while(issue<published && live<qd){
            int add=credits();
            if(used+add>cap || (barrier && live && a[issue].issued%grain==0))break;
            auto& b=a[issue]; if(b.first<0)b.first=t;
            int length=lanes[b.refs+b.issued];
            io.submit(t,pages[b.offset+b.issued],(issue<<bits)|b.issued,length);
            payload+=length*1024;
            ++live;used+=add;
            if(++b.issued==b.n)++issue;
        }
        maxqd=std::max(maxqd,live);peak=std::max(peak,used);
    };
    auto advance=[&](T end, bool stop_ready=false){
        for(;;){
            T t=io.next_time();
            if(t>end || t==INT64_MAX)break;
            auto tag=io.step(); if(tag<0)continue;
            account(t);
            --live; ++received;
            int k=tag>>bits,idx=tag&((1<<bits)-1);
            auto& b=a[k];
            int j=(arrival?b.returned:idx)/grain;
            auto& s=b.groups[j];

            ++b.returned;
            s.records+=refs[b.refs+idx];
            if(b.returned==b.n)b.last=t;
            if(!--s.left){
                s.ready=t;
                while(b.queued<int(b.groups.size()) && !b.groups[b.queued].left)
                    ready.emplace_back(k,b.queued++);
            }
            fill(t);
            if(stop_ready && !ready.empty()){end=t;break;}
        }
        assert(end!=INT64_MAX && end>=now);
        now=end;account(end);
    };
    int events=0;
    while(finished<nb){
        if(ready.empty() && published<std::min(finished+2,nb)){
            auto& b=a[published];
            b.front=now;
            advance(now+tt(meta[published*10+4]));
            b.publish=now;++published;fill(now);
            continue;
        }
        T startwait=now;
        if(ready.empty())advance(INT64_MAX,true);
        assert(!ready.empty());
        auto [k,j]=ready.front();ready.pop_front();
        auto& b=a[k];auto& s=b.groups[j];auto m=meta+k*10;
        auto w=work+(int(m[9])+j)*6;
        assert(!s.left && s.ready<=now && j==b.scored);
        ++b.scored;
        int np=std::min(grain,b.n-j*grain);
        T start=now;
        advance(now+tt(w[0]+w[3]));
        double frac=double(s.records)/b.records;
        T core=now,free=tt(frac*m[5]+w[1]),busy=std::max(free,tt(frac*m[6]));
        assert(free>0);
        T base=io.busy(now);
        // During real receiver writes run at the E017 busy rate. The new
        // lower bound is monotone, so no page is ever simulated past a release.
        double loss=1.-double(free)/busy;
        T end=core+free;
        do{
            advance(end);
            end=core+free+llround(loss*(io.busy(now)-base));
        }while(end>now);
        T done=now;
        assert(done>=core+free && done<=core+busy+1);
        advance(now+tt(w[2]));
        assert(used>=np);
        double r[]={double(b.row),double(j),b.admit/hz,b.front/hz,b.publish/hz,b.first/hz,
          s.ready/hz,start/hz,core/hz,done/hz,now/hz,(start-startwait)/hz,
          (done-core-free)/hz,double(used),double(np),double(s.records),free/hz,busy/hz,
          j==0?m[7]:0.,w[3],w[4],w[5],w[1],j==0?m[8]:0.,double(live),double(b.returned)};
        std::copy(r,r+26,log+26*events++);
        used-=(reserve?grain:np);fill(now);
        if(b.scored==int(b.groups.size())){
            assert(b.returned==b.n && b.last<=now);
            if(finished+2<nb)a[finished+2].admit=now;
            ++finished;
        }
    }
    assert(total==received && !used && !live && io.next_time()==INT64_MAX && io.busy(now)==payload);
    double values[]={now/hz,active/hz,blocked/hz,starved/hz,saturated/hz,depth/hz,
                    double(peak),double(maxqd),double(received),io.busy(now)/hz};
    std::copy(values,values+10,stats);
    return events;
}
