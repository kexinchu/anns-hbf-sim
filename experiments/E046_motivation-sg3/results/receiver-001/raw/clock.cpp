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

// Each admitted B4 starts with a cold cache. Within B4 the controller survives
// all dependency barriers. External GPU time is charged by the timeline reducer.
static void group(std::ifstream &sq,std::ostream &out,U first,U offset,U count,U sink) {
    using namespace gpu_ftl;
    auto geom=sg3::geometry;
    StaticDeviceDescription desc(geom,{sg3::mocs,8,true,true},{sg3::mocs,Tick{100000000},geom.block_group_dlus()},{sg3::cores,{}});
    EventQueue events;
    auto cfg=sg3::read_config(2,false);
    DeviceDriver dev(desc,cfg,events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0},geom.host_channels,geom.channel_bytes(),dlu_bytes);
    HostConfiguration hc;
    hc.hints=ReadHintMode::AllRegular;
    hc.read_burst=hc.bound_read_ids=true;
    hc.port_read_limit=sg3::ids;
    hc.max_logical_fragments=0;
    HostDriver host(dev,events,mapping,hc);
    U tail=0;
    std::deque<std::pair<U,Job>> acks;
    StaticBurstStream hbf(dev,host,[&](Job j,U ps) {
        tail=std::max(tail,ps*3)+sink;
        acks.emplace_back(tail,j);
    },{});
    sq.seekg(offset*sizeof(PageCommand));
    U total=0;
    std::vector<PageCommand> cmd;
    std::vector<char> landed;
    for(U k=0;k<count;++k) {
        U n;std::cin>>n;
        U r=first+k;
        require(n && n<=slot_pages,"invalid round");
        cmd.resize(n);
        require(bool(sq.read(reinterpret_cast<char*>(cmd.data()),n*sizeof(cmd[0]))),"truncated SQ");
        U now=sg3::ps_ceil(tail)*3, start=now, port=now, peak=0;
        auto stats=hbf.counters();
        Slot slot{};Window win{};
        require(slot.open(r+1,n),"epoch");
        landed.assign(n,0);
        while(win.returned!=n) {
            constexpr U never=UINT64_MAX;
            auto e=events.next_time();
            U hw=e?e->value*3:never;
            U ack=acks.empty()?never:acks.front().first;
            U send=win.issued<n && win.issued-win.returned<credit_limit?std::max(now,port):never;
            U next=std::min({hw,ack,send});
            require(next!=never && next>=now,"clock stalled");
            now=next;
            if(now==hw){events.run_next();continue;}
            if(now==ack) {
                auto &job=acks.front().second;
                auto j=job.id-1-total;
                auto &c=job.command;
                require(j<n && !landed[j] && c.destination%slot_pages==j,"incorrect ACK");
                Completion cq{u32(j),c.destination,c.epoch,0};
                require(cq.matches(cmd[j],j,n) && win.retire(1) && slot.acknowledge(r+1,1),"bad CQ");
                landed[j]=1;acks.pop_front();continue;
            }
            U i=win.issued;
            if(i%bell_pages==0) require(slot.publish(std::min<U>(n-i,bell_pages)),"invalid bell");
            const auto c=cmd[i];
            require(c.valid(r+1,n) && win.issue(1),"invalid SQ");
            U ps=sg3::ps_ceil(now);
            events.schedule_at(Tick{ps},EventPhase::Arrival,[&,job=Job{total+i+1,c.page(),r,ps,c}]{hbf.offer(job);});
            port=now+3000;peak=std::max<U>(peak,win.issued-win.returned);
        }
        require(acks.empty() && !events.pending() && slot.score(r+1) && slot.release(r+1),"not drained");
        auto after=hbf.counters();
        require(after[1]-stats[1]==n*21334 && after[2]+after[3]-stats[2]-stats[3]==n,"bad SG3 bytes");
        require(3*(after[0]-stats[0])<=now-start && now==tail,"interval check");
        out<<n<<' '<<now-start<<' '<<after[0]-stats[0]<<' '<<after[1]-stats[1]<<' '<<after[2]-stats[2]<<' '<<peak<<'\n';
        total+=n;
    }
    std::ostringstream audit;hbf.check(total,audit);
}
}
int main(int argc,char** argv) {
    using namespace hbf_eventlab;
    try {
        require(argc==3,"need output and sink ticks");
        U sink=std::stoull(argv[2]);
        std::ofstream out(argv[1]);out.exceptions(std::ios::badbit|std::ios::failbit);
        std::string cur,path;
        std::ifstream sq;
        U first,offset,count;
        while(std::cin>>path>>first>>offset>>count) {
            if(path!=cur) {sq.close();sq.open(path,std::ios::binary);cur=path;}
            group(sq,out,first,offset,count,sink);
        }
        return 0;
    } catch(std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
