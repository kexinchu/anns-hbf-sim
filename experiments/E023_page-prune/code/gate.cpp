// CPU-only closed-loop extension of E021 service.cpp and E022 replay.py.
// Preserve the two original slab boundaries after compaction. One 2 GiB
// lease per started slab. No front may consume an as-yet unpublished slab.
#include "../../E020_return-path/code/variable.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <deque>
#include <vector>
using T = int64_t;
static constexpr double hz = 3e9;
static constexpr int qd = 20000, bits = 20, grain = 524288;
static constexpr int cap = 2 * grain;
static T tt(double ms) { return llround(hz * ms); }

struct Slab {
    int n = 0, offset = 0, issued = 0, returned = 0, records = 0;
    T publish = -1, first = -1, ready = -1;
};
struct Batch {
    int row, returned = 0, queued = 0, scored = 0;
    T admit = 0, front = 0;
    std::array<Slab, 2> slabs;
};

extern "C" int gate(int nb, const double *meta, const double *work,
        const int *pages, const int *refs, const uint8_t *lanes, double *log, double *stats) {
    assert(nb > 0 && nb <= 1024);
    const int window = std::min(nb, 2);
    Controller io;
    std::vector<Batch> a(nb);
    std::deque<std::pair<int,int>> ready, pending;
    int total=0, maxqd=0, peak=0, live=0, used=0, published=0, finished=0, received=0;
    for(int k=0; k<nb; ++k) {
        auto& b=a[k]; auto m=meta+10*k;
        b.row=m[0];
        for(int j=0; j<2; ++j) {
            auto& s=b.slabs[j];
            s.n=m[j+1];
            s.offset=int(m[3])+(j?b.slabs[0].n:0);
            assert(s.n>0 && s.n<=grain);
            total+=s.n;
        }
    }
    T last=0, saturated=0, starved=0, blocked=0, active=0, now=0, payload=0;
    double depth=0;
    auto publish = [&](int k,int j) {
        auto& s=a[k].slabs[j];
        assert(s.publish<0);
        s.publish=now;
        pending.emplace_back(k,j);
    };
    auto account = [&](T t) {
        T dt=t-last;
        assert(dt>=0);
        last=t;
        depth+=live*double(dt);
        if(live)active+=dt;
        if(live==qd)saturated+=dt;
        else if(!pending.empty() && used==cap &&
                a[pending.front().first].slabs[pending.front().second].issued==0)blocked+=dt;
        else starved+=dt;
    };
    auto fill = [&](T t) {
        while(!pending.empty() && live<qd) {
            auto [k,j]=pending.front();
            auto& s=a[k].slabs[j];
            if(!s.issued) {
                if(used+grain>cap)break;
                used+=grain;
                s.first=t;
                assert(s.first>=s.publish && s.publish>=0);
            }
            int index=s.offset+s.issued;
            // The tag is slab-relative. No inferred boundary from the new counts.
            io.submit(t,pages[index],((2*k+j)<<bits)|s.issued,lanes[index]);
            payload+=lanes[index]*1024;
            ++live;
            if(++s.issued==s.n)pending.pop_front();
        }
        maxqd=std::max(maxqd,live);
        peak=std::max(peak,used);
    };
    auto advance = [&](T end, bool stop_ready=false) {
        for(;;) {
            T t=io.next_time();
            if(t>end || t==INT64_MAX)break;
            auto tag=io.step();
            if(tag<0)continue;
            account(t);
            --live; ++received;
            int k=tag>>(bits+1), j=(tag>>bits)&1, idx=tag&((1<<bits)-1);
            auto& b=a[k]; auto& s=b.slabs[j];
            assert(idx<s.issued && s.returned<s.n);
            ++b.returned;
            s.records+=refs[s.offset+idx];
            if(++s.returned==s.n) {
                s.ready=t;
                while(b.queued<2 && b.slabs[b.queued].ready>=0)
                    ready.emplace_back(k,b.queued++);
            }
            fill(t);
            if(stop_ready && !ready.empty()){end=t;break;}
        }
        assert(end!=INT64_MAX && end>=now);
        now=end;
        account(end);
    };
    int events=0;
    while(finished<nb) {
        if(ready.empty() && published<std::min(finished+window,nb)) {
            const int k=published++;
            auto& b=a[k]; auto m=meta+10*k;
            assert(b.admit<=now);
            b.front=now;
            advance(now+tt(m[4]));
            publish(k,0);
            if(!m[5])publish(k,1);
            fill(now);
            continue;
        }
        T startwait=now;
        if(ready.empty())advance(INT64_MAX,true);
        assert(!ready.empty());
        auto [k,j]=ready.front(); ready.pop_front();
        auto& b=a[k]; auto& s=b.slabs[j]; auto m=meta+10*k;
        auto w=work+(int(m[9])+j)*6;
        assert(s.returned==s.n && s.ready>=0 && s.ready<=now && j==b.scored);
        ++b.scored;
        T start=now;
        advance(now+tt(w[0]+w[3]));
        T core=now, free=tt(w[1]), busy=std::max(free,tt(w[4]));
        assert(free>0);
        T base=io.busy(now);
        // E021/E022 HBM arbitration. Extend only by overlapping receive writes.
        double loss=1.-double(free)/busy;
        T end=core+free;
        do {
            advance(end);
            end=core+free+llround(loss*(io.busy(now)-base));
        } while(end>now);
        T done=now;
        assert(done>=core+free && done<=core+busy+1);
        advance(now+tt(w[2]));
        assert(used>=grain);
        bool gated=(j==0 && m[5]!=0);
        const T fee=gated ? tt(m[6]) : 0;
        double r[]={double(b.row),double(j),b.admit/hz,b.front/hz,s.publish/hz,b.slabs[0].first/hz,
          s.ready/hz,start/hz,core/hz,done/hz,now/hz,(start-startwait)/hz,
          (done-core-free)/hz,double(used),double(s.n),double(s.records),free/hz,busy/hz,
          j==0?m[7]:0.,w[3],w[4],w[5],w[1],j==0?m[8]:0.,double(live),double(b.returned),
          s.first/hz,fee/hz};
        std::copy(r,r+28,log+28*events++);
        // Other published slabs may use this lease during feedback. The
        // second slab itself is invisible until the new page decision ends.
        used-=grain;
        fill(now);
        if(gated) {
            advance(now+fee);
            publish(k,1);
            fill(now);
        }
        if(j==1) {
            assert(b.returned==b.slabs[0].n+b.slabs[1].n);
            if(finished+window<nb)a[finished+window].admit=now;
            ++finished;
        }
    }
    assert(total==received && !used && !live && ready.empty() && pending.empty());
    assert(io.next_time()==INT64_MAX && io.busy(now)==payload);
    double values[]={now/hz,active/hz,blocked/hz,starved/hz,saturated/hz,depth/hz,
                    double(peak),double(maxqd),double(received),io.busy(now)/hz};
    std::copy(values,values+10,stats);
    return events;
}
