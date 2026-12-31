// T053 reference clock. No code imports from the production controller.
// Variable channel transfers share one heap. Fixed-duration read completions
// and non-overlapping sink writes can instead be consumed in order.
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <tuple>
#include <vector>
using Tick=int64_t;
constexpr Tick NEVER=std::numeric_limits<Tick>::max();
constexpr int QD=20000;
struct RefClock {
    struct Done { Tick t; int id; };
    using Tx=std::tuple<Tick,int,int>; // completion, service-start rank, id
    std::priority_queue<Tx,std::vector<Tx>,std::greater<Tx>> tx;
    std::deque<Done> sense,wire;
    std::vector<std::deque<int>> pending;
    const int *pages;
    const unsigned char *lanes;
    const Tick read_time;
    int live=0,peak=0,serial=0;
    Tick finish=0,bytes=0;
    RefClock(const int *p,const unsigned char *selected,int extra=0):
        pending(QD+16),pages(p),lanes(selected),read_time((20+extra)*Tick(3000000)){}
    int width(int id) const {return lanes ? lanes[id] : 4;}
    Tick next() const {
        return std::min({sense.empty()?NEVER:sense.front().t,
                       tx.empty()?NEVER:std::get<0>(tx.top()),
                       wire.empty()?NEVER:wire.front().t});
    }
    Tick writes(Tick now) const {return bytes-std::max<Tick>(0,finish-now);}
    void launch(Tick at,int unit){
        int id=pending[unit].front();
        if(unit<QD) sense.push_back({at+read_time,id});
        else tx.emplace(at+16000*width(id),++serial,id);
    }
    void accept(Tick at,int unit,int id){
        pending[unit].push_back(id);
        if(pending[unit].size()==1)launch(at,unit);
    }
    void advance(Tick at,int unit,int id){
        assert(pending[unit].front()==id);
        pending[unit].pop_front();
        if(!pending[unit].empty())launch(at,unit);
    }
    void issue(Tick at,int id){
        ++live;peak=std::max(peak,live);
        assert(live<=QD && at<=next() && width(id)>=1 && width(id)<=4);
        accept(at,pages[id]%QD,id);
    }
    int event(){
        Tick now=next();assert(now!=NEVER);
        if(!sense.empty()&&sense.front().t==now){
            int id=sense.front().id;sense.pop_front();
            advance(now,pages[id]%QD,id);
            accept(now,QD+pages[id]%16,id);
        }else if(!tx.empty()&&std::get<0>(tx.top())==now){
            int id=std::get<2>(tx.top());tx.pop();
            advance(now,QD+pages[id]%16,id);
            auto size=width(id)*1024;
            bytes+=size;
            finish=std::max(now,finish)+size;
            wire.push_back({finish,id});
        }else{
            int id=wire.front().id;wire.pop_front();
            --live;
            return id;
        }
        return -1;
    }
};
