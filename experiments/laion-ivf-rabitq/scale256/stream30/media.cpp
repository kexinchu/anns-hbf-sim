// Shared simulated 4 KiB HBF controller. One tick = 1/3 ns.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <vector>

using Tick = int64_t;
constexpr int Channels = 16, Units = 20000, QD = 20000, ColdBase = 7500000;
constexpr Tick Sense = 60000, Transfer = 64, Inf = std::numeric_limits<Tick>::max()/4;
using Callback = double(*)(int, int, int, int);
struct Stat {
    double gpu = 0, media = 0, overlap = 0, out_area = 0;
    Tick returns = 0, max_out = 0, peak_buffer = 0, max_slot = 0;
    Tick counts[2][7]{};
};
struct GroupStat {
    Tick stall[2]{}, counts[2][7]{};
};
enum Counter {spec_issued,spec_waste,need_cached,need_inflight,need_miss,queued_cancelled,demand_issued};
enum Status : uint8_t {absent,waiting_spec,waiting_demand,inflight,returned};
struct Row {
    std::vector<int> physical;
    std::vector<uint8_t> useful;
    std::vector<Tick> gpu;
    std::vector<std::vector<int>> spec, needs;
    std::vector<bool> snapshot;
};
struct Trace {
    int stages;
    bool incremental = false;
    std::vector<Row> rows;
    Trace(int n,int s,const Tick* gpu,const int* pages,const Tick* range,
          const int* spec,const Tick* spec_off,const int* needs,const Tick* need_off) : stages(s),rows(n) {
        for(int i=0;i<n;++i){
            Row& row=rows[i];row.physical.assign(pages+range[i],pages+range[i+1]);
            row.useful.resize(row.physical.size());
            row.gpu.assign(gpu+i*s,gpu+(i+1)*s);
            for(int j=0;j<s;++j){
                int index=(i*s+j)*2;
                auto a=spec_off[index],b=spec_off[index+1];
                row.snapshot.push_back(a>=0);
                if(a>=0) row.spec.emplace_back(spec+a,spec+b);
                else row.spec.emplace_back();
                a=need_off[index];b=need_off[index+1];row.needs.emplace_back(needs+a,needs+b);
                for(int p:row.needs.back())row.useful.at(p)=true;
            }
        }
    }
};
struct Job {
    const Row& row;
    int id,slot,trace_id,next=0,gate=0,out=0,buffer=0,n_spec=0;
    std::vector<uint8_t> status,gates;
    std::vector<int> generation,pending[2];
    size_t head[2]{};
    int remaining[2]{};
    Tick reveal=0;
    bool ended=false;
    Job(const Row& r,int id0,int slot0,int row0):row(r),id(id0),slot(slot0),trace_id(row0),
        status(r.physical.size()),gates(r.physical.size()),generation(r.physical.size(),-1){}
};
struct Event {
    Tick t,sequence; int job,page; bool returning;
    bool operator<(const Event& r)const{
        if(t!=r.t)return t>r.t;
        if(returning!=r.returning)return returning>r.returning;
        return sequence>r.sequence; // FIFO for simultaneous readiness on a channel
    }
};
struct Sim {
    const Trace& trace;
    const Tick* arrivals;
    const int* row_ids;
    int n,cut,cap;
    bool speculate;
    Tick start,now=0,endtime=Inf;
    std::array<Tick,Units> unit{};
    std::array<Tick,Channels> channel{};
    std::priority_queue<Event> events;
    std::vector<std::unique_ptr<Job>> jobs;
    std::vector<int> slots;
    int admitted=0,completed=0,executor=-1,rr=0,out=0,buffer=0;
    Tick gpu_done=Inf,sequence=0;
    Tick* finished;Tick* drained;
    Stat st;
    Callback callback;
    GroupStat* groups=nullptr;
    Sim(const Trace& data,int count,int w,const Tick* arrivals0,const int* rows0,
        int cut0,Tick start0,int cap0,bool spec,Tick* done,Tick* drains,Callback cb):
        trace(data),arrivals(arrivals0),row_ids(rows0),n(count),cut(cut0),cap(cap0),speculate(spec),start(start0),
        jobs(count),slots(w,-1),finished(done),drained(drains),callback(cb){}

    void count(Job& j,int p,Counter stat){
        int kind=j.row.physical[p] < ColdBase;
        if(j.id>=cut)++st.counts[kind][stat];
        if(groups)++groups[j.id].counts[kind][stat];
    }
    void need(Job& j,const std::vector<int>& pages){
        for(int p:pages){
            auto status=j.status[p];
            if(status==returned){count(j,p,need_cached);continue;}
            if(j.gates[p])continue; // input uniqueness is also checked by Python
            j.gates[p]=true;++j.gate;
            if(groups)++j.remaining[j.row.physical[p] < ColdBase];
            if(status==inflight)count(j,p,need_inflight);
            else {
                count(j,p,need_miss);
                j.status[p]=waiting_demand;
                j.pending[0].push_back(p);
            }
        }
    }
    void update_spec(Job& j,int stage){
        if(!speculate || !j.row.snapshot[stage])return;
        const auto& snapshot=j.row.spec[stage];
        if(trace.incremental){
            for(int p:snapshot)if(j.status[p]==absent){
                j.pending[1].push_back(p);
                j.status[p]=waiting_spec;
            }
            return;
        }
        for(int p:snapshot)j.generation[p]=stage;
        auto& pending=j.pending[1];
        for(size_t i=j.head[1];i<pending.size();++i){
            int p=pending[i];
            if(j.status[p]==waiting_spec && j.generation[p]!=stage){
                count(j,p,queued_cancelled);j.status[p]=absent;
            }
        }
        pending.clear();j.head[1]=0;
        for(int p:snapshot){
            if(j.status[p]==absent || j.status[p]==waiting_spec){
                pending.push_back(p);j.status[p]=waiting_spec;
            }
        }
    }
    void release(Job& j){
        drained[j.id]=now;
        jobs[j.id].reset();
    }
    void terminal(Job& j){
        if(completed==n-1)endtime=now;
        finished[j.id]=now;++completed;
        slots[j.slot]=-1;j.ended=true;
        for(size_t i=j.head[1];i<j.pending[1].size();++i){
            int p=j.pending[1][i];
            if(j.status[p]==waiting_spec)count(j,p,queued_cancelled);
        }
        // Already issued transactions keep their credits and landing capacity.
        // Retire the query immediately, and discard dead responses on arrival.
        buffer-=j.buffer-j.out;
        j.buffer=j.out;
        if(!j.out)release(j);
    }
    void gpu_completion(){
        if(gpu_done!=now)return;
        Job& j=*jobs[executor];
        executor=-1;gpu_done=Inf;
        int stage=j.next++;
        j.reveal=now;
        need(j,j.row.needs[stage]);
        update_spec(j,stage);
        if(j.next==trace.stages&&!j.gate)terminal(j);
    }
    void media_completions(){
        while(!events.empty() && events.top().t==now){
            auto e=events.top();events.pop();
            Job& j=*jobs[e.job];int p=e.page;
            if(!e.returning){
                int ch=j.row.physical[p]%Channels;
                channel[ch]=std::max(channel[ch],now)+Transfer;
                events.push({channel[ch],e.sequence,e.job,p,true});
            }else{
                --out;--j.out;
                if(now>start && now<=endtime)++st.returns;
                j.status[p]=returned;
                if(j.ended){
                    --buffer;--j.buffer;
                    if(!j.out)release(j);
                }else if(j.gates[p]){
                    j.gates[p]=false;--j.gate;
                    if(groups){
                        int kind=j.row.physical[p] < ColdBase;
                        if(--j.remaining[kind]==0)groups[j.id].stall[kind]+=now-j.reveal;
                    }
                    if(!j.gate && j.next==trace.stages)terminal(j);
                }
            }
        }
    }
    void admit(){
        for(size_t s=0;s<slots.size();++s){
            if(slots[s]>=0 || admitted==n || arrivals[admitted]>now)continue;
            int row=row_ids[admitted];
            jobs[admitted]=std::make_unique<Job>(trace.rows[row],admitted,int(s),row);
            slots[s]=admitted++;
        }
    }
    bool launch(){
        if(executor>=0)return true;
        for(int id:slots)if(id>=0&&!jobs[id]->gate && (executor<0 || id<executor))executor=id;
        if(executor<0)return true;
        Job& j=*jobs[executor];
        Tick work=j.row.gpu[j.next];
        if(callback){
            double ms=callback(j.slot,j.id,j.trace_id,j.next);
            if(!(ms>=0))return false;
            work=static_cast<Tick>(ms*3000000.+.5);
        }
        gpu_done=now+work;return true;
    }
    bool issue(int q){
        for(size_t i=0;i<slots.size();++i){
            int slot=int((rr+i)%slots.size()),id=slots[slot];
            if(id<0)continue;
            auto& j=*jobs[id];
            if(q && j.n_spec>=cap)continue;
            auto& h=j.head[q];auto& list=j.pending[q];
            int wanted=q?waiting_spec:waiting_demand;
            while(h<list.size() && j.status[list[h]]!=wanted)++h;
            if(h==list.size())continue;
            int p=list[h++];int phys=j.row.physical[p];
            j.status[p]=inflight;
            if(q){
                ++j.n_spec;count(j,p,spec_issued);
                if(!j.row.useful[p])count(j,p,spec_waste);
            }else count(j,p,demand_issued);
            ++j.out;++j.buffer;++out;++buffer;
            auto& t=unit[phys%Units];t=std::max(now,t)+Sense;
            events.push({t,sequence++,id,p,false});
            rr=(slot+1)%slots.size();
            st.max_slot=std::max(st.max_slot,Tick(j.buffer));
            st.peak_buffer=std::max(st.peak_buffer,Tick(buffer));
            if(now>=start && now<=endtime)st.max_out=std::max(st.max_out,Tick(out));
            return true;
        }
        return false;
    }
    bool run(){
        while(completed<n || !events.empty()){
            // A response at the reveal tick is a completed cache hit.
            media_completions();gpu_completion();admit();
            if(!launch())return false;
            while(out<QD && (issue(0)||issue(1))){}
            if(completed==n && events.empty())break;
            Tick next=std::min(gpu_done,events.empty()?Inf:events.top().t);
            if(admitted<n && std::find(slots.begin(),slots.end(),-1)!=slots.end())next=std::min(next,arrivals[admitted]);
            if(next<now || next==Inf)return false;
            Tick dt=std::max<Tick>(0,std::min(next,endtime)-std::max(now,start));
            if(executor>=0)st.gpu+=dt;
            if(out){st.media+=dt;st.out_area+=double(out)*dt;if(executor>=0)st.overlap+=dt;
                    if(dt)st.max_out=std::max(st.max_out,Tick(out));}
            now=next;
        }
        return buffer==0 && out==0;
    }
};
extern "C" Trace* build_trace(int n,int s,const Tick* gpu,const int* pages,const Tick* range,
                                const int* spec,const Tick* so,const int* need,const Tick* no){
    return new Trace(n,s,gpu,pages,range,spec,so,need,no);
}
extern "C" void free_trace(Trace* trace){delete trace;}
extern "C" void set_incremental_prefetch(Trace* trace){trace->incremental=true;}
extern "C" int run_trace(Trace* d,int n,int slots,const Tick* arrivals,const int* rows,
                         int cut,Tick start,int cap,bool prefetch,Tick* done,Tick* drain,Stat* result,Callback cb){
    Sim sim(*d,n,slots,arrivals,rows,cut,start,cap,prefetch,done,drain,cb);
    if(!sim.run())return 1;
    *result=sim.st;return 0;
}
extern "C" int run_trace_detail(Trace* d,int n,int slots,const Tick* arrivals,const int* rows,
                                int cut,Tick start,int cap,bool prefetch,Tick* done,Tick* drain,
                                Stat* result,Callback cb,GroupStat* groups){
    Sim sim(*d,n,slots,arrivals,rows,cut,start,cap,prefetch,done,drain,cb);
    sim.groups=groups;
    if(!sim.run())return 1;
    *result=sim.st;return 0;
}
