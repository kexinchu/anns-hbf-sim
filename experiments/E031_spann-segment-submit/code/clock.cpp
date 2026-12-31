// The physical controller and its meters come from the frozen E027 source.
// Each prefix independently becomes issue-eligible. Scoring retains the two
// original 524288-page slabs. Gate and issue output use ticks, not ms.
#include "controller.hpp"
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
    int eligible=0, next_start=0, segment=0;
    T admit=0,front=0,publish=0,first=-1,last=-1;
    std::vector<Group> groups;
};

// Optional receiver-side aliasing. Legacy engines own one result per NAND read.
struct DirectReads {
    int lookup(int, int) const { return -1; }
    void publish(int, int, int, int, T) {}
    void miss(int, int, T) {}
    template<class Deliver> void share(int, int, int, T, Deliver) { assert(false); }
    template<class Deliver> void ack(int tag, T t, Deliver deliver) { deliver(tag,t); }
    void release(int, int, T) {}
};
template<typename IssueRead, typename FirstReceive, typename Receiver=DirectReads>
int run_segmented(int nb, int grain, int cap, int window, const double* meta,
    const double *work,const int *refs,double *log,double *stats,
    const int* gate_offsets, const int* ends, const T* gate_delays, T* seen, T* score_rx, T* front_rx,
    IssueRead issue_read, FirstReceive first_receive, Receiver&& receiver=DirectReads{}){
    assert(nb>0 && nb<=(1<<(31-bits)) && window>0 && grain>0 && cap>=grain);
    window=std::min(window,nb);
    Controller io;
    T payload=0;
    std::vector<Batch> a(nb);
    std::deque<std::pair<int,int>> ready;
    int total=0,maxqd=0,peak=0,issue=0,live=0,used=0,published=0,finished=0;
    int64_t received=0, delivered=0;
    for(int k=0;k<nb;k++){
        auto& b=a[k];auto m=meta+k*10;
        b.segment=gate_offsets[k];
        b.row=m[0];b.n=m[1];b.records=m[2];b.offset=m[3];b.refs=total;total+=b.n;
        assert(b.n<(1<<bits) && b.n>0 && b.records>0);
        for(int i=0;i<b.n;i+=grain)b.groups.push_back({std::min(grain,b.n-i)});
    }
    // Reserve a full group at first issue, including the partially filled tail.
    // Receive ACK restores QD only. Merge and release restore the HBM slots.
    T last=0,saturated=0,starved=0,blocked=0,active=0,now=0;
    double depth=0;
    auto credits=[&](){
        return a[issue].issued % grain==0 ? grain : 0;
    };
    auto account=[&](T t){
        T dt=t-last; assert(dt>=0); last=t;
        depth+=live*double(dt);
        if(live)active+=dt;
        if(live==qd)saturated+=dt;
        else if(issue<published && a[issue].issued<a[issue].eligible && used+credits()>cap)blocked+=dt;
        else starved+=dt;
    };
    auto deliver=[&](int tag,T t){
        ++delivered;
        int k=tag>>bits,idx=tag&((1<<bits)-1);
        auto& b=a[k];
        int j=idx/grain;
        auto& s=b.groups[j];

        if (++b.returned==1) first_receive(k,t);
        s.records+=refs[b.refs+idx];
        if(b.returned==b.n)b.last=t;
        if(!--s.left){
            s.ready=t;
            while(b.queued<int(b.groups.size()) && !b.groups[b.queued].left)
                ready.emplace_back(k,b.queued++);
        }
    };
    auto fill=[&](T t){
        while(issue<published){
            auto& b=a[issue];
            if (b.issued == b.eligible) break;
            int add=credits();
            if(used+add>cap)break;
            const int offset=b.offset+b.issued;
            const int tag=(issue<<bits)|b.issued;
            const int source=receiver.lookup(tag,offset);
            if(source<0 && live==qd) break;
            if(b.first<0)b.first=t;
            if(b.issued==b.next_start){
                assert(b.segment<gate_offsets[issue+1] && t>=seen[3*b.segment]);
                seen[3*b.segment+1]=t;
                b.next_start=ends[b.segment];
            }
            if(b.issued+1==b.next_start){
                seen[3*b.segment+2]=t;
                ++b.segment;
            }
            used+=add;
            if(source<0){
                int length=issue_read(io,t,offset,b.refs+b.issued,tag);
                payload+=length*1024;
                ++live;
                receiver.miss(tag,offset,t);
            }else{
                receiver.share(source,tag,offset,t,deliver);
            }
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
            receiver.ack(static_cast<int>(tag),t,deliver);
            fill(t);
            if(stop_ready && !ready.empty()){end=t;break;}
        }
        assert(end!=INT64_MAX && end>=now);
        now=end;account(end);
    };
    // First W admissions occur at time zero. Any completed batch admits
    // one new batch, independently of its own ordinal in the input.
    int events=0;
    while(finished<nb){
        if(ready.empty() && published<std::min(finished+window,nb)){
            auto& b=a[published];
            assert(b.admit<=now);
            b.front=now;
            const int k=published++;
            const T rx_begin=io.busy(now);
            const T gpu_end=b.front+tt(meta[k*10+4]);
            const int lo=gate_offsets[k], hi=gate_offsets[k+1];
            assert(lo<hi && ends[hi-1]==b.n);
            for(int g=lo;g<hi;++g){
                const T at=b.front+gate_delays[g];
                assert(at>=now && at<=gpu_end && ends[g]>b.eligible && ends[g]<=b.n);
                advance(at);
                if(g==lo)b.publish=at;
                seen[3*g]=at;
                receiver.publish(k,b.eligible,ends[g],b.offset,at);
                b.eligible=ends[g];
                fill(at);
            }
            // Continue occupying the one non-preemptive GPU through prep and
            // any remaining builder work, even if some pages have already arrived.
            advance(gpu_end);
            front_rx[k]=io.busy(now)-rx_begin;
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
        T core=now,free=tt(frac*m[5]+w[1]),busy=std::max(free,tt(frac*m[6]+w[4]));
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
        score_rx[events]=io.busy(now)-base;
        assert(done>=core+free && done<=core+busy+1);
        advance(now+tt(w[2]));
        assert(used>=grain);
        double r[]={double(b.row),double(j),b.admit/hz,b.front/hz,b.publish/hz,b.first/hz,
          s.ready/hz,start/hz,core/hz,done/hz,now/hz,(start-startwait)/hz,
          (done-core-free)/hz,double(used),double(np),double(s.records),free/hz,busy/hz,
          j==0?m[7]:0.,w[3],w[4],w[5],w[1],j==0?m[8]:0.,double(live),double(b.returned)};
        std::copy(r,r+26,log+26*events++);
        receiver.release(k,j,now);
        used-=grain;fill(now);
        if(b.scored==int(b.groups.size())){
            assert(b.returned==b.n && b.last<=now);
            if(finished+window<nb)a[finished+window].admit=now;
            ++finished;
        }
    }
    assert(total==delivered && !used && !live && io.next_time()==INT64_MAX && io.busy(now)==payload);
    double values[]={now/hz,active/hz,blocked/hz,starved/hz,saturated/hz,depth/hz,
                    double(peak),double(maxqd),double(received),io.busy(now)/hz};
    std::copy(values,values+10,stats);
    return events;
}

extern "C" int segmented(int nb, int grain, int cap, int window, const double* meta,
    const double *work,const int *pages,const int *refs,const uint8_t *lanes,double *log,double *stats,
    const int* gate_offsets, const int* ends, const T* gate_delays, T* seen, T* score_rx, T* front_rx){
    auto issue=[&](Controller& io,T at,int offset,int local,int tag){
        int length=lanes[local];
        io.submit(at,pages[offset],tag,length);
        return length;
    };
    return run_segmented(nb,grain,cap,window,meta,work,refs,log,stats,
                         gate_offsets,ends,gate_delays,seen,score_rx,front_rx,issue,[](int,T){});
}

