#include <queue>
// Frozen, full-page ANNS stream on EventLab. This specialization only accepts
// immutable, successful, single-burst reads. It coalesces callbacks for the 64
// beats (no observer before the last beat) and indexes the ready sets by age.
// Compare against hbf_detailed_read with E038/driver/parity.py.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "sg3_profile.hpp"
#include "sg3_mailbox.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace hbf_eventlab {
using U=std::uint64_t;
namespace fs=std::filesystem;
static void require(bool ok,const char* msg) {
    if(!ok) throw std::runtime_error(msg);
}
struct Job {
    U id, page, group, offer;
    gpu_ftl::PageCommand command;
};
struct Stamp {
    Job job;
    U handoff=0, accepted=0, sense=0, media=0, finish=0, decode=0, egress=0, response=0, done=0, axi=0;
};
// All timings here are EventLab ps. The outer producer and ACK clock are
// separately represented in thirds of a ps to retain the measured GPU bills.
class StaticBurstStream {
    struct Read {
        Stamp t;
        PhysicalNandAddress a;
        U ticket=0;
        CacheFill fill{};
        std::optional<ReadResultLease> result;
        ReadResultId slot{};
    };
    struct Lane {
        std::deque<Read*> wait;
        bool active=false;
    };
    struct Channel {
        U tx_free=0, accepted=0, link=0;
        bool wake=false, pump=false;
        std::deque<Job> pending;
        std::map<U,Read*> ready, egress;
    };
    std::array<Channel,16> channels;
    std::array<Lane,2048> lanes;
    DeviceDriver& d;
    HostDriver& host;
    EventQueue& q;
    const ExecutionConfiguration& cfg;
    U tx,rx, cache_hits=0,senses=0,peak_active=0,peak_port=0,peak_egress=0,peak_ingress=0;
    U peak_accepted=0, max_queue=0, handoffs=0,accepted=0,delivered=0,cache_stalls=0;
    U any_ps=0, wire_end=0, last_start=0;
    U host_wait=0,bank_wait=0,egress_wait=0,link_wait=0;
    std::ofstream trace;
    std::function<void(Job,U)> receive;
    U now() const {return q.now().value;}
    Lane& lane(BankKey b) {
        auto k=d.arbitration_key(b);
        return lanes.at((k.channel*4+k.die)*32+k.bank);
    }
    void send(ChannelId ch) {
        auto& c=channels[ch];
        auto& port=host.channels_[ch];
        auto& ingress=d.channels_[ch]->rx;
        if(c.pending.empty() || c.wake || !ingress.fits(0) ||
           port.busy_read_ids.size()>=std::min<U>(host.config_.port_read_limit,
                d.description().configuration().mocs_selected)) return;
        if(now()<c.tx_free) {
            c.wake=true;
            q.schedule_at(Tick{c.tx_free},EventPhase::Completion,[this,ch]{
                channels[ch].wake=false;
                send(ch);
            });
            return;
        }
        Job j=c.pending.front();
        c.pending.pop_front();
        while(!port.busy_read_ids.insert(port.next_read_id).second)
            port.next_read_id=(port.next_read_id+1)%16384;
        const auto addr=sg3::decode(ch,j.command.local64);
        auto* r=new Read{};
        r->t.job=j;
        r->a=addr.physical();
        r->t.axi=port.next_read_id;
        port.next_read_id=(port.next_read_id+1)%16384;
        r->t.handoff=now();
        host_wait+=now()-j.offer;
        require(ingress.reserve(0),"RX reservation failed");
        peak_ingress=std::max<U>(peak_ingress,ingress.entries());
        peak_port=std::max<U>(peak_port,port.busy_read_ids.size());
        ++handoffs;
        c.tx_free=now()+tx;
        q.schedule_at(Tick{c.tx_free+cfg.ucie.overhead.request_fixed_latency.value},
            EventPhase::Arrival,[this,r]{admit(r);});
        if(!c.pending.empty()) send(ch);
    }
    void admit(Read* r) {
        auto ch=r->a.channel;
        d.channels_[ch]->rx.release(0);
        r->t.accepted=now();
        ++accepted;
        peak_accepted=std::max(peak_accepted,++channels[ch].accepted);
        if(!hit(r)) {
            auto& l=lane(bank_of(r->a));
            l.wait.push_back(r);
            if(!l.active) issue(l);
        }
        send(ch);
    }
    bool hit(Read* r) {
        r->result=d.cache_.pin(r->a);
        if(!r->result) return false;
        ++cache_hits;
        decode(r,cfg.media_timing.cache_access.value);
        return true;
    }
    void issue(Lane& l) {
        if(l.active || l.wait.empty()) return;
        Read* r=l.wait.front();
        auto b=bank_of(r->a);
        PageData scratch;
        auto fill=d.cache_.begin_fill(r->a,d.media_.sample(r->a,scratch));
        if(!fill) {++cache_stalls;return;}
        l.wait.pop_front();
        l.active=true;
        r->fill=*fill;
        r->result=d.cache_.pin_fill(*fill,0);
        r->ticket=d.runtime_.acquire(d.arbitration_key(b),MediaOperationKind::Read,q.now());
        peak_active=std::max<U>(peak_active,d.runtime_.active());
        r->t.sense=now();
        bank_wait+=now()-r->t.accepted;
        ++senses;
        q.schedule_at(Tick{now()+cfg.media_timing.sense.value},EventPhase::Completion,[this,r]{
            r->t.media=now();
            q.schedule_at(d.core_transfer(bank_of(r->a)),EventPhase::Completion,[this,r]{finish(r);});
        });
    }
    void finish(Read* r) {
        r->t.finish=now();
        auto b=bank_of(r->a);
        d.cache_.finish_fill(r->fill);
        d.runtime_.release(d.arbitration_key(b),r->ticket);
        auto& l=lane(b);
        l.active=false;
        // Probe sleepers for a newly visible page before evicting another tag.
        for(auto it=l.wait.begin();it!=l.wait.end();) {
            if((*it)->t.job.page==r->t.job.page && hit(*it)) it=l.wait.erase(it);
            else ++it;
        }
        decode(r,0);
        issue(l);
    }
    void decode(Read* r,U access) {
        q.schedule_at(Tick{now()+access+cfg.read_decode.value},EventPhase::Completion,[this,r]{
            r->t.decode=now();
            channels[r->a.channel].ready.emplace(r->t.job.id,r);
            request_pump(r->a.channel);
        });
    }
    void request_pump(ChannelId ch) {
        auto& c=channels[ch];
        if(c.pump) return;
        c.pump=true;
        q.schedule_at(q.now(),EventPhase::Arrival,[this,ch]{pump(ch);});
    }
    void pump(ChannelId ch) {
        auto& c=channels[ch];
        c.pump=false;
        while(!c.ready.empty()) {
            auto slot=d.egress_.reserve_read(ch,dlu_bytes);
            if(!slot) break;
            auto* r=c.ready.begin()->second;
            c.ready.erase(c.ready.begin());
            r->slot=*slot;
            const auto& a=r->a;
            U base=((a.block*256+a.page)*128+a.die*32+a.bank)*16+ch;
            // The immutable payload is the contiguous token interval [lo,lo+63].
            auto lo=r->result->load();
            require(lo.value==base*64+1 && r->result->beat(63).value==lo.value+63,"incorrect page");
            d.egress_.store(*slot,lo);
            r->result.reset();
            r->t.egress=now();
            egress_wait+=now()-r->t.decode;
            c.egress.emplace(r->t.job.id,r);
            peak_egress=std::max<U>(peak_egress,d.egress(ch).entries());
            issue(lane(bank_of(a)));
        }
        auto& busy=d.channels_[ch]->response_busy;
        if(busy || c.egress.empty()) return;
        auto* r=c.egress.begin()->second;
        c.egress.erase(c.egress.begin());
        busy=true;
        c.link+=rx;
        require(now()>=last_start,"unsorted response intervals");
        last_start=now();
        any_ps+=now()+rx-std::max(wire_end,now());
        wire_end=now()+rx;
        r->t.response=now();
        link_wait+=now()-r->t.egress;
        q.schedule_at(Tick{now()+rx},EventPhase::Completion,[this,ch]{
            d.channels_[ch]->response_busy=false;
            request_pump(ch);
        });
        q.schedule_at(Tick{now()+rx+cfg.ucie.overhead.response_fixed_latency.value},
            EventPhase::Completion,[this,r]{deliver(r);});
    }
    void deliver(Read* r) {
        auto& t=r->t;
        t.done=now();
        auto ch=r->a.channel;
        require(d.egress_.load(r->slot).value>0,"empty delivery");
        d.egress_.release(r->slot);
        --channels[ch].accepted;
        require(host.channels_[ch].busy_read_ids.erase(t.axi)==1,"unknown port ID");
        ++delivered;
        if(trace.is_open()) {
            trace<<t.job.id<<','<<t.job.page<<','<<t.job.offer<<','<<t.handoff<<','<<t.accepted<<','
                 <<t.sense<<','<<t.media<<','<<t.finish<<','<<t.decode<<','<<t.egress<<','<<t.response
                 <<','<<t.done<<','<<t.axi<<'\n';
        }
        receive(t.job,t.done);
        delete r;
        request_pump(ch);
        send(ch);
    }
public:
    StaticBurstStream(DeviceDriver& dev,HostDriver& h,std::function<void(Job,U)> receiver,fs::path path)
        :d(dev),host(h),q(dev.events_),cfg(dev.configuration()),
         tx(cfg.ucie.transfer(0,cfg.ucie.overhead.request_control_bytes).value),
         rx(cfg.ucie.transfer(dlu_bytes,cfg.ucie.overhead.response_control_bytes).value),
         receive(std::move(receiver)) {
        if(!path.empty()) {
            trace.exceptions(std::ios::badbit|std::ios::failbit);
            trace.open(path);
            trace<<"id,page,offer,handoff,accepted,sense,media,finish,decode,egress,response,done,axi\n";
        }
    }
    void offer(Job j) {
        require(j.page<(1u<<27),"logical DLU outside 512 GiB");
        auto ch=j.command.channel_width&15;
        auto& p=channels[ch].pending;
        p.push_back(j);
        max_queue=std::max<U>(max_queue,p.size());
        send(ch);
    }
    std::array<U,4> counters() const {return {any_ps,rx*delivered,senses,cache_hits};}
    void check(U count,std::ostream& out) {
        U max_link=0;
        for(ChannelId ch=0;ch<16;++ch) {
            auto& c=channels[ch];
            require(!c.accepted && c.pending.empty() && c.ready.empty() && c.egress.empty() &&
                    host.channels_[ch].busy_read_ids.empty() && !d.ingress(ch).entries() && !d.egress(ch).entries(),
                    "channel not drained");
            max_link=std::max(max_link,c.link);
        }
        require(!q.pending() && !d.runtime_.active() && !d.cache_.protected_slots() &&
                !d.cache_.filling_slots() && count==handoffs && count==accepted &&
                count==senses+cache_hits && count==delivered,"incomplete execution");
        if(trace.is_open()) trace.close();
        require(any_ps>=max_link && any_ps<=rx*delivered,"bad union");
        out<<",\"wire_any_ps\":"<<any_ps;
        out<<",\"senses\":"<<senses<<",\"cache_hits\":"<<cache_hits<<",\"cache_stalls\":"<<cache_stalls
           <<",\"delivered\":"<<delivered<<",\"peak_arb\":"<<peak_active<<",\"peak_port\":"<<peak_port
           <<",\"peak_accepted\":"<<peak_accepted<<",\"peak_egress\":"<<peak_egress
           <<",\"peak_ingress\":"<<peak_ingress<<",\"peak_channel_pending\":"<<max_queue
           <<",\"host_wait_ps\":"<<host_wait<<",\"bank_wait_ps\":"<<bank_wait
           <<",\"egress_wait_ps\":"<<egress_wait<<",\"response_wait_ps\":"<<link_wait
           <<",\"max_link_ps\":"<<max_link<<",\"link_busy_ps\":"<<rx*delivered
           <<",\"events\":"<<q.executed()<<",\"drained\":true";
    }
};

// Compact event calendar for the E039 immutable, successful SG3 burst path.
// Test against the original StaticBurstStream with the identical driver.
// All internal times are integer ps. All offers are aligned to a ps.
struct Packet { U id, round; unsigned encoded; };
struct Observer {
    U any=0, wire=0, end=0, last=0, sense=0, hits=0, received=0;
};
using Callback=std::function<void(Packet,U)>;
constexpr U INF=UINT64_MAX;
struct Calendar {
    struct Line {unsigned page=UINT32_MAX, refs=0; bool filling=false; U age=0;};
    struct R { Packet pkt; int next=-1; Line* line=nullptr; };
    std::array<R,20001> slots{};
    int vacant=0;
    struct Fifo {int first=-1,last=-1;};
    void put(Fifo& f, int j) {
        if(f.first<0) f.first=j; else slots[f.last].next=j;
        f.last=j;slots[j].next=-1;
    }
    int take(Fifo& f) {int j=f.first; f.first=slots[j].next;return j;}
    struct Lane {Fifo waiting; bool active=false; Line line[2];};
    struct Channel {
        Fifo waiting;
        unsigned inflight=0,receiving=0,egress=0;
        U core[2]={},tx=0;
        bool wake=false, pumping=false, busy=false;
        std::vector<int> ready, port;
    };
    std::array<Lane,2048> lanes{};
    std::array<Channel,16> port{};
    enum Kind : unsigned {Wake, Sensed, Done, Decode, End, Deliver, Admit, Pump};
    struct Event {
        U at,seq;
        unsigned j; Kind k;
        bool operator<(const Event& b)const {
            if(at!=b.at)return at>b.at;
            if((k>=Admit)!=(b.k>=Admit))return k>=Admit;
            return seq>b.seq;
        }
    };
    std::priority_queue<Event> events;
    U now=0,seq=0,age=0;
    Observer o;
    Callback receive;
    explicit Calendar(Callback cb):receive(cb) {
        for(int i=0;i<20001;i++)slots[i].next=i+1;
    }
    U next()const {return events.empty()?INF:events.top().at*3;}
    void schedule(U when,Kind kind,int j) {events.push({when,++seq,unsigned(j),kind});}
    int lane(int i) {return ((slots[i].pkt.encoded>>6)&127)*16+(slots[i].pkt.encoded&15);}
    int ch(int i) {return slots[i].pkt.encoded&15;}
    void offer(Packet p,U ps) {
        now=ps;
        int i=vacant;require(i<20001,"slot overflow");vacant=slots[i].next;
        auto c=p.encoded&15;
        slots[i].pkt=p;put(port[c].waiting,i);send(c);
    }
    void send(int c) {
        auto& v=port[c];
        if(v.wake || v.waiting.first<0 || v.receiving>=16 || v.inflight>=128)return;
        if(now<v.tx){v.wake=true;schedule(v.tx,Wake,c);return;}
        int i=take(v.waiting);
        ++v.inflight;++v.receiving;v.tx=now+63;
        schedule(v.tx+23000,Admit,i);
        if(v.waiting.first>=0)send(c);
    }
    void decode(int i,Line* l) {
        ++l->refs;slots[i].line=l;
        schedule(now+100100,Decode,i);++o.hits;
    }
    void issue(Lane& l) {
        if(l.active || l.waiting.first<0)return;
        Line* s=nullptr;
        for(auto& x:l.line)if(!x.refs && !x.filling && (!s || x.age<s->age))s=&x;
        if(!s)return;
        int i=take(l.waiting);
        *s=Line{slots[i].pkt.encoded,1,true,++age};slots[i].line=s;l.active=true;
        schedule(now+2000000,Sensed,i);++o.sense;
    }
    void admit(int i) {
        int c=ch(i);--port[c].receiving;
        auto& l=lanes[lane(i)];
        for(auto& s:l.line)if(!s.filling && s.page==slots[i].pkt.encoded) {
            decode(i,&s);send(c);return;
        }
        put(l.waiting,i);issue(l);send(c);
    }
    void finish(int i) {
        auto& l=lanes[lane(i)];l.active=false;
        auto* s=slots[i].line;s->filling=false;
        int prev=-1;
        for(int j=l.waiting.first;j>=0;j=slots[j].next) {
            if(slots[j].pkt.encoded!=s->page){prev=j;continue;}
            if(prev<0)l.waiting.first=slots[j].next;else slots[prev].next=slots[j].next;
            if(l.waiting.last==j)l.waiting.last=prev;
            decode(j,s);
        }
        schedule(now+100000,Decode,i);issue(l);
    }
    void request(int c) {
        if(!port[c].pumping){port[c].pumping=true;schedule(now,Pump,c);}
    }
    int oldest(std::vector<int>& list) {
        auto best=list.begin();
        for(auto i=best+1;i!=list.end();++i)
            if(slots[*i].pkt.id<slots[*best].pkt.id)best=i;
        int j=*best;*best=list.back();list.pop_back();return j;
    }
    void pump(int c) {
        auto& v=port[c];v.pumping=false;
        while(!v.ready.empty() && v.egress<8) {
            int j=oldest(v.ready);++v.egress;
            --slots[j].line->refs;v.port.push_back(j);issue(lanes[lane(j)]);
        }
        if(v.busy || v.port.empty())return;
        int j=oldest(v.port);v.busy=true;
        const U until=now+21334;
        o.any+=until-std::max(o.end,now);o.end=until;o.wire+=21334;
        schedule(until,End,c);schedule(until+3000,Deliver,j);
    }
    void step() {
        Event e=events.top();events.pop();now=e.at;int i=e.j;
        switch(e.k) {
        case Wake:port[i].wake=false;send(i);break;
        case Admit:admit(i);break;
        case Sensed:{
            U& t=port[ch(i)].core[(slots[i].pkt.encoded>>6)&1];
            t=std::max(t,now)+32000;schedule(t+2000,Done,i);break;}
        case Done:finish(i);break;
        case Decode:port[ch(i)].ready.push_back(i);request(ch(i));break;
        case Pump:pump(i);break;
        case End:port[i].busy=false;request(i);break;
        case Deliver:{
            int c=ch(i);
            --port[c].egress;--port[c].inflight;++o.received;
            receive(slots[i].pkt,now);
            slots[i].next=vacant;vacant=i;request(c);send(c);break;}
        }
    }
    Observer check(U n) {
        require(events.empty() && o.received==n && o.sense+o.hits==n && o.any<=o.wire,"drain failed");
        for(auto& c:port)require(!c.inflight && !c.receiving && !c.egress && c.waiting.first<0 && !c.busy,"live port");
        for(auto& l:lanes)require(!l.active && l.waiting.first<0 && !l.line[0].refs && !l.line[1].refs,"live plane");
        return o;
    }
};

// Reference backend: directly run the E046 instrumented E039 EventLab controller.
struct Detailed {
    Geometry geom=sg3::geometry;
    StaticDeviceDescription desc{geom,{sg3::mocs,8,true,true},{sg3::mocs,Tick{100000000},geom.block_group_dlus()},{sg3::cores,{}}};
    EventQueue events;
    ExecutionConfiguration cfg=sg3::read_config(2,false);
    DeviceDriver dev{desc,cfg,events};
    RoundRobinInterleaver mapping{GlobalByteAddress{0},geom.host_channels,geom.channel_bytes(),dlu_bytes};
    static HostConfiguration config() {
        HostConfiguration h;h.hints=ReadHintMode::AllRegular;
        h.read_burst=h.bound_read_ids=true;h.port_read_limit=sg3::ids;h.max_logical_fragments=0;return h;
    }
    HostDriver host{dev,events,mapping,config()};
    StaticBurstStream hbf;
    explicit Detailed(Callback cb):hbf(dev,host,[cb](Job j,U ps){
        cb(Packet{j.id,j.group,j.command.local64|(j.command.channel_width&15)},ps);
    },{}) {}
    void offer(Packet p,U ps) {
        auto cmd=gpu_ftl::PageCommand{p.encoded&~63u,0,64|(p.encoded&15),unsigned(p.round+1)};
        events.schedule_at(Tick{ps},EventPhase::Arrival,[this,j=Job{p.id,cmd.page(),p.round,ps,cmd}]{hbf.offer(j);});
    }
    U next(){auto t=events.next_time();return t?t->value*3:INF;}
    void step(){events.run_next();}
    Observer check(U n) {
        std::ostringstream out;hbf.check(n,out);
        auto a=hbf.counters();
        return {a[0],a[1],0,0,a[2],a[3],n};
    }
};

template<class Dev> void diagnose(char** argv) {
    std::ifstream dt(argv[2],std::ios::binary),sq(argv[3],std::ios::binary);
    std::ifstream ack(argv[4],std::ios::binary),clock(argv[5],std::ios::binary);
    U input=0,received=0,count=0,tail=0;
    Dev dev([&](Packet p,U ps) {
        std::uint32_t o,t;
        require(bool(ack.read((char*)&o,4)) && bool(clock.read((char*)&t,4)),"read prefix");
        received+=t;tail=std::max(tail,ps*3)+4096;
        require(p.id==o+1 && tail==received,"callback divergence");
        if(count>=3577356 && count<=3577361)
            std::cout<<argv[1]<<','<<count<<','<<o<<','<<p.round+1<<','<<(p.encoded&15)<<','<<ps<<','<<tail<<'\n';
        ++count;
    });
    for(U i=0;i<3600000;i++) {
        std::uint32_t d;
        gpu_ftl::PageCommand c;
        require(bool(sq.read((char*)&c,sizeof(c))) && bool(dt.read((char*)&d,4)),"short SQ");
        input+=d;
        while(dev.next()<=input)dev.step();
        dev.offer(Packet{i+1,c.epoch-1,c.local64|(c.channel_width&15)},sg3::ps_ceil(input));
    }
    require(count>3577361,"not reached");
    std::cerr<<"validated "<<count<<" original completions before input #3600000\n";
}
}
int main(int argc,char** argv) {
    if(argc!=6)return 2;
    using namespace hbf_eventlab;
    try {
        if(std::string(argv[1])=="calendar")diagnose<Calendar>(argv);
        else diagnose<Detailed>(argv);
    }catch(std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
