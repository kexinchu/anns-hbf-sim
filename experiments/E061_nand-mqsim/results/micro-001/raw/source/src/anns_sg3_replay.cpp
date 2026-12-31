// Frozen, full-page ANNS stream on EventLab. This specialization only accepts
// immutable, successful, single-burst reads. It coalesces callbacks for the 64
// beats (no observer before the last beat) and indexes the ready sets by age.
// Compare against hbf_detailed_read with E038/driver/parity.py.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "sg3_profile.hpp"
#include "sg3_limits.hpp"
#include "sg3_refresh.hpp"
#include "sg3_mailbox.hpp"
#include "nand_read.hpp"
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
        sg3::ReadNand::Request media;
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
    sg3::Refresh* refresh;
    sg3::ReadNand* nand;
    DeviceDriver& d;
    HostDriver& host;
    EventQueue& q;
    const ExecutionConfiguration& cfg;
    U tx,rx, cache_hits=0,senses=0,peak_active=0,peak_port=0,peak_egress=0,peak_ingress=0;
    U peak_accepted=0, max_queue=0, handoffs=0,accepted=0,delivered=0,cache_stalls=0;
    U host_wait=0,bank_wait=0,egress_wait=0,link_wait=0;
    std::ofstream trace;
    std::function<void(Job,U)> receive;
    U now() const {return q.now().value;}
    Lane& lane(BankKey b) {
        auto k=d.arbitration_key(b);
        if(nand && nand->grouped) k.bank=0; // one pending-command FIFO per die
        return lanes.at((k.channel*4+k.die)*32+k.bank);
    }
    void send(ChannelId ch) {
        auto& c=channels[ch];
        auto& port=host.channels_[ch];
        auto& ingress=d.channels_[ch]->rx;
        if(c.pending.empty() || c.wake || !ingress.fits(0) ||
           port.busy_read_ids.size()>=std::min<U>(host.config_.port_read_limit,
                d.description().configuration().mocs_selected)) return;
        if(refresh && refresh->stopped(c.pending.front().page))return;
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
        if(refresh)refresh->handoff(j.page);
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
    bool hit(Read* r,bool joined=false) {
        r->result=d.cache_.pin(r->a);
        if(!r->result) return false;
        ++cache_hits;
        if(nand) {
            nand->hit(r->media,r->a,now(),joined);
            transfer(r); // a latch hit saves tR, not the TSV transfer or ECC
        } else decode(r,cfg.media_timing.cache_access.value);
        return true;
    }
    bool reserve(Read* r) {
        PageData scratch;
        auto fill=d.cache_.begin_fill(r->a,d.media_.sample(r->a,scratch));
        if(!fill) {++cache_stalls;return false;}
        r->fill=*fill;
        r->result=d.cache_.pin_fill(*fill,0);
        r->ticket=d.runtime_.acquire(d.arbitration_key(bank_of(r->a)),MediaOperationKind::Read,q.now());
        peak_active=std::max<U>(peak_active,d.runtime_.active());
        r->t.sense=now();
        bank_wait+=now()-r->t.accepted;
        ++senses;
        return true;
    }
    void issue(Lane& l) {
        if(l.active || l.wait.empty()) return;
        if(nand && nand->grouped) { issue_group(l); return; }
        Read* r=l.wait.front();
        if(!reserve(r)) return;
        l.wait.pop_front();
        l.active=true;
        U delay=cfg.media_timing.sense.value;
        if(nand) {
            auto cmd=nand->issue(1,r->a.page,delay);
            nand->start(r->media,r->a,r->fill,cmd,now());
            delay=cmd.latency;
        }
        q.schedule_at(Tick{now()+delay},EventPhase::Completion,[this,r]{
            sensed(r);
            if(nand && nand->release_at_sense) advance(lane(bank_of(r->a)));
        });
    }
    void issue_group(Lane& l) {
        // Only requests already accepted by this die with an available
        // latch are offered to MQSim. Never look ahead for group members.
        std::vector<mqsim_nand::Candidate> candidates;
        std::vector<Read*> eligible;
        for(auto* r:l.wait) {
            if(!d.cache_.can_fill(bank_of(r->a))) continue;
            candidates.push_back({r->a.bank,r->a.page});
            eligible.push_back(r);
        }
        if(candidates.empty()) { ++cache_stalls; return; }
        auto ids=mqsim_nand::select(candidates);
        require(!ids.empty() && ids.front()==0,"invalid MQSim selection");
        auto cmd=nand->issue(ids.size(),eligible.front()->a.page,cfg.media_timing.sense.value);
        std::vector<Read*> batch;
        for(auto id:ids) {
            auto* r=eligible.at(id);
            require(!r->ticket && reserve(r),"conflicting MQSim group");
            nand->start(r->media,r->a,r->fill,cmd,now());
            batch.push_back(r);
        }
        std::erase_if(l.wait,[](const Read* r){return r->ticket!=0;});
        l.active=true;
        q.schedule_at(Tick{now()+cmd.latency},EventPhase::Completion,[this,batch=std::move(batch)]{
            for(auto* r:batch) sensed(r);
            advance(lane(bank_of(batch.front()->a)));
        });
    }
    void advance(Lane& l) {
        l.active=false;
        issue(l);
    }
    void release(Read* r) {
        d.runtime_.release(d.arbitration_key(bank_of(r->a)),r->ticket);
        r->media.arb_release=now();
    }
    void wake_waiters(Read* r) {
        auto& l=lane(bank_of(r->a));
        for(auto it=l.wait.begin();it!=l.wait.end();) {
            if((*it)->t.job.page==r->t.job.page && hit(*it,true)) it=l.wait.erase(it);
            else ++it;
        }
    }
    void sensed(Read* r) {
        r->t.media=now();
        if(nand) {
            nand->complete(r->media,r->a,now());
            d.cache_.finish_fill(r->fill);
        }
        transfer(r);
        if(nand) {
            wake_waiters(r);
            if(nand->release_at_sense) release(r);
        }
    }
    void transfer(Read* r) {
        auto done=d.core_transfer(bank_of(r->a));
        if(nand) nand->transfer(r->media,now());
        q.schedule_at(done,EventPhase::Completion,[this,r]{finish(r);});
    }
    void finish(Read* r) {
        r->t.finish=now();
        if(nand && (nand->release_at_sense || !r->ticket)) {
            decode(r,0);
            return;
        }
        if(!nand) d.cache_.finish_fill(r->fill);
        release(r);
        if(!nand) wake_waiters(r);
        decode(r,0);
        advance(lane(bank_of(r->a)));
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
            if(nand) nand->unpin(r->media,a,now());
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
            if(nand) nand->record(r->media,r->a,t.job.id,t.egress);
            trace<<t.job.id<<','<<t.job.page<<','<<t.job.offer<<','<<t.handoff<<','<<t.accepted<<','
                 <<t.sense<<','<<t.media<<','<<t.finish<<','<<t.decode<<','<<t.egress<<','<<t.response
                 <<','<<t.done<<','<<t.axi<<'\n';
        }
        receive(t.job,t.done);
        if(refresh)refresh->delivered(t.job.page);
        delete r;
        request_pump(ch);
        send(ch);
    }
public:
    StaticBurstStream(DeviceDriver& dev,HostDriver& h,std::function<void(Job,U)> receiver,fs::path path,sg3::Refresh* maintenance,fs::path out,sg3::ReadNand* media)
        :refresh(maintenance),nand(media),d(dev),host(h),q(dev.events_),cfg(dev.configuration()),
         tx(cfg.ucie.transfer(0,cfg.ucie.overhead.request_control_bytes).value),
         rx(cfg.ucie.transfer(dlu_bytes,cfg.ucie.overhead.response_control_bytes).value),
         receive(std::move(receiver)) {
        if(refresh)refresh->bind([this](BankKey b){return d.core_transfer(b);},
                                 [this](unsigned ch){send(ch);},out);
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
        if(nand) nand->finish(count,senses,out);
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

struct Group {
    U count=0,front_fee=0,pre=0,free=0,busy=0,post=0,publish_fee=0,visible=0;
    U offset=0,issued=0,left=0,first=0,last=0,ready=0;
};
struct Batch {
    U admit=0,front=0,publish=0,queued=0;
};
constexpr U never=UINT64_MAX, grain=gpu_ftl::slot_pages, qd=gpu_ftl::credit_limit;
static std::vector<std::uint32_t> stream(const fs::path& path,U n,bool prefix) {
    static_assert(std::endian::native==std::endian::little);
    if(!prefix) require(fs::file_size(path)==n*4,"incorrect input size");
    std::ifstream in(path,std::ios::binary);
    std::vector<std::uint32_t> v(n);
    require(bool(in.read(reinterpret_cast<char*>(v.data()),n*4)),"truncated page input");
    return v;
}
static void run(fs::path in,std::string rep,U tr,bool strict,fs::path out,U limit,bool wire,fs::path shared,fs::path image,const sg3::Limits& limits,std::string policy,fs::path plan,std::string nand_mode) {
    std::array<Group,32> g{};
    std::array<Batch,16> b{};
    std::ifstream fees(in/"fees.csv");
    std::string line;
    std::getline(fees,line);
    if(!line.empty() && line.back()=='\r')line.pop_back();
    const std::string layout="rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks";
    const bool measured=line==layout+",publish_ticks";
    require(measured || line==layout,"unexpected fee schema");
    require(!measured || wire,"measured publication requires GPU SQ");
    U total=0,ng=0;
    while(std::getline(fees,line)) {
        if(!line.empty() && line.back()=='\r')line.pop_back();
        require(std::count(line.begin(),line.end(),',')==(measured?9:8) &&
                line.find_first_not_of("0123456789,")==std::string::npos,"bad fee columns");
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream fields(line);
        std::string pass;
        U k,j;
        Group a;
        require(bool(fields>>pass>>k>>j>>a.count>>a.front_fee>>a.pre>>a.free>>a.busy>>a.post),"bad fees");
        if(measured)require(bool(fields>>a.publish_fee) && a.publish_fee && a.publish_fee<30000000000ULL,"bad publish fee");
        if(pass!=rep) continue;
        require(ng<32 && k==ng/2 && j==ng%2 && a.count && a.count<=grain && (j || a.count==grain)
                && a.free && a.busy>=a.free && a.front_fee<30000000000ULL,"invalid group");
        a.offset=total;
        total+=a.count;
        a.left=a.count;
        g[ng++]=a;
    }
    require(ng==32 && total==11559448 && limit<=grain,"unexpected workload");
    if(limit) {
        ng=1;
        g[0].left=g[0].count=total=limit;
    }
    std::unique_ptr<sg3::Mailbox> mailbox;
    if(!shared.empty())mailbox=std::make_unique<sg3::Mailbox>(shared,image);
    std::vector<gpu_ftl::PageCommand> commands;
    if(wire && !mailbox){
        auto path=in/("commands"+rep+".bin");
        if(!limit)require(fs::file_size(path)==total*sizeof(gpu_ftl::PageCommand),"incorrect SQ size");
        std::ifstream f(path,std::ios::binary);
        commands.resize(total);
        require(bool(f.read(reinterpret_cast<char*>(commands.data()),total*sizeof(commands[0]))),"truncated SQ");
    }
    const auto pages=wire?std::vector<std::uint32_t>{}:stream(in/("pages"+rep+".u32"),total,limit);
    const auto dest=wire||limit?std::vector<std::uint32_t>{}:stream(in/("dest"+rep+".u32"),total,false);
    std::array<gpu_ftl::Slot,2> state{};
    gpu_ftl::Window window{};
    U bells=0;
    std::vector<std::uint32_t> ack_order;
    if(wire)ack_order.reserve(total);
    std::vector<bool> landed(limit && wire?grain:total);
    fs::create_directories(out);
    for(auto file:{"nand.csv","trace.csv","groups.csv","stats.json","ack.u32","bells.csv","consumed.bin","snapshots.csv","launches.csv","moves.csv","physical.u32"})
        require(!fs::exists(out/file),"refusing to overwrite an existing run");
    std::ofstream log;
    log.exceptions(std::ios::failbit|std::ios::badbit);
    log.open(out/"groups.csv");
    log<<"batch,group,pages,admit,front,publish,first,last,ready,start,core,done,end,wait,overlap,slots,live\n";
    std::ofstream bell_log,consumed;
    if(wire){
        bell_log.exceptions(std::ios::failbit|std::ios::badbit);
        bell_log.open(out/"bells.csv");
        bell_log<<"epoch,first_ordinal,count,visible_ticks,consume_ticks\n";
        if(mailbox){
            consumed.exceptions(std::ios::failbit|std::ios::badbit);
            consumed.open(out/"consumed.bin",std::ios::binary);
        }
    }
    auto geom=sg3::geometry;
    StaticDeviceDescription desc(geom,{sg3::mocs,8,true,true},{sg3::mocs,Tick{100000000},geom.block_group_dlus()},{sg3::cores,{}});
    EventQueue events;
    auto cfg=sg3::read_config(tr,strict);
    if(limits.enabled) {
        require(wire && shared.empty() && strict==(limits.parallel==1),"inconsistent limits and arbitration");
        cfg.arbitration_banks_per_die=limits.parallel==8 ? 0 : sg3::banks*limits.parallel;
    }
    sg3::Bursts sent,acked;
    std::unique_ptr<sg3::Refresh> refresh;
    std::vector<std::uint32_t> original;
    if(!policy.empty()) {
        require(!limit && limits.enabled && limits.parallel==8 && measured && tr==2,
                "maintenance requires a complete 8-plane 2us GPU stream");
        refresh=std::make_unique<sg3::Refresh>(policy,plan,events,cfg.media_timing.sense.value);
        original.reserve(total);
        for(U i=0;i<ng;++i) {
            auto& a=g[i];
            a.publish_fee+=refresh->publish_fee[i];
            a.pre+=refresh->cq_fee[i];
            for(U j=0;j<a.count;++j) {
                auto& cmd=commands[a.offset+j];
                require(cmd.valid(i+1,a.count),"malformed logical SQ");
                original.push_back(cmd.page());
            }
        }
    }
    std::unique_ptr<sg3::ReadNand> nand;
    if(!nand_mode.empty()) {
        cfg.cache_hit_recency=true;
        nand=std::make_unique<sg3::ReadNand>(nand_mode,limits.parallel,limit?out/"nand.csv":fs::path{});
    }
    U core_wait=0,core_busy=0;
    cfg.core_observer=[&](ChannelId ch,unsigned core,Tick t,Tick start,Tick end){
        if(nand) nand->observe(ch,core,t,start,end);
        core_wait+=start.value-t.value;
        core_busy+=end.value-start.value;
    };
    DeviceDriver dev(desc,cfg,events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0},geom.host_channels,geom.channel_bytes(),dlu_bytes);
    HostConfiguration hc;
    hc.hints=ReadHintMode::AllRegular;
    hc.read_burst=hc.bound_read_ids=true;
    hc.port_read_limit=sg3::ids;
    hc.max_logical_fragments=0;
    HostDriver host(dev,events,mapping,hc);
    U now=0,port=0,live=0,peak_qd=0,slots=0,peak_slots=0,tail=0,rx_ticks=0,ack_count=0;
    U issue=0,published=0,finished=0,peak_sink=0;
    std::array<U,2> release_at{};
    const U nb=limit?1:16;
    std::deque<U> ready;
    std::deque<std::pair<U,Job>> acks;
    StaticBurstStream hbf(dev,host,[&](Job j,U ps){
        tail=std::max(tail,ps*3)+limits.sink_ticks;
        rx_ticks+=limits.sink_ticks;
        acks.emplace_back(tail,j);
        peak_sink=std::max<U>(peak_sink,acks.size());
    },limit?out/"trace.csv":fs::path{},refresh.get(),out,nand.get());
    auto busy=[&]{return rx_ticks-(tail>now?tail-now:0);};
    // The FIFO releases its credit only on the serial GPU sink's ACK. A
    // partially filled tail still holds an entire 2 GiB slot until scored.
    U snap=0,released=0;
    auto next_snapshot=[&]{
        if(!refresh || snap>=ng || snap/2>=published || snap>=released+2)return never;
        U base=std::max(b[snap/2].publish,release_at[snap%2]);
        if(snap)base=std::max(base,g[snap-1].visible);
        return base+g[snap].publish_fee;
    };
    auto can_issue=[&]{
        return (!refresh || issue<snap) && issue<ng && issue/2<published && live<qd && (g[issue].issued || slots<2);
    };
    // A separate publisher must respect both slot lifetime and SQ order.
    auto visible=[&]{
        auto& a=g[issue];
        if(!a.issued) {
            U base=std::max(b[issue/2].publish,release_at[issue%2]);
            if(issue)base=std::max(base,g[issue-1].visible);
            a.visible=base+a.publish_fee;
        }
        return a.visible;
    };
    auto fill=[&]{
        if(!can_issue() || now<port || now<visible()) return;
        auto& a=g[issue];
        if(!a.issued) {a.first=now; peak_slots=std::max(peak_slots,++slots);}
        U index=a.offset+a.issued;
        const U at=sg3::ps_ceil(now);
        auto& slot=state[issue%2];
        if(!a.issued)require(slot.open(issue+1,a.count),"slot reused before score");
        if(a.issued%gpu_ftl::bell_pages==0) {
            const U span=std::min<U>(a.count-a.issued,gpu_ftl::bell_pages);
            require(slot.publish(span),"SQ publication overflow");
            ++bells;
            if(wire)bell_log<<issue+1<<','<<index<<','<<span<<','<<a.visible<<','<<now<<'\n';
        }
        auto cmd=mailbox?mailbox->read(issue+1,a.issued,a.count,index):
                 wire?commands.at(index):gpu_ftl::encode(pages.at(index),limit?index:dest.at(index),issue+1);
        require(cmd.valid(issue+1,limit?grain:a.count) && window.issue(1),"invalid command or credit");
        if(mailbox)consumed.write(reinterpret_cast<const char*>(&cmd),sizeof(cmd));
        // The device cannot see a fractional-ps arrival early.
        events.schedule_at(Tick{at},EventPhase::Arrival,[&,job=Job{index+1,cmd.page(),issue,at,cmd}]{
            hbf.offer(job);
        });
        port=now+3ull*limits.issue_ps;
        if(limits.enabled) sent.add(now);
        peak_qd=std::max(peak_qd,++live);
        a.last=now;
        if(++a.issued==a.count) ++issue;
    };
    auto advance=[&](U end){
        for(;;) {
            auto next=events.next_time();
            U hw=next?next->value*3:never;
            U ack=acks.empty()?never:acks.front().first;
            U send=can_issue()?std::max({now,port,visible()}):never;
            U freeze=next_snapshot();
            U t=std::min({hw,ack,send,freeze});
            if(t>end || t==never) break;
            require(t>=now,"time reversal");
            now=t;
            if(t==hw) {events.run_next();continue;}
            if(t==ack) {
                auto j=acks.front().second;
                acks.pop_front();
                auto& a=g[j.group];
                const U index=j.id-1;
                const auto& cmd=j.command;
                const U landing=cmd.destination-grain*(j.group%2);
                require(j.page==cmd.page() && landing<(limit?grain:a.count) && !landed.at(a.offset+landing),
                        "incorrect or duplicate destination");
                landed[a.offset+landing]=true;
                const gpu_ftl::Completion cq{std::uint32_t(index),cmd.destination,cmd.epoch,0};
                require(cq.matches(cmd,index,limit?grain:a.count) && window.retire(1) &&
                        state[j.group%2].acknowledge(cmd.epoch,1),"stale completion");
                if(refresh)refresh->acknowledge(original[index],cmd.page(),now);
                if(wire)ack_order.push_back(index);
                if(mailbox)mailbox->ack(ack_count,cq,j.page);
                if(limits.enabled) acked.add(now);
                ++ack_count;
                --live;
                if(!--a.left) {
                    a.ready=now;
                    U k=j.group/2;
                    auto& x=b[k];
                    while(x.queued<2 && k*2+x.queued<ng && !g[k*2+x.queued].left)
                        ready.push_back(k*2+x.queued++);
                }
            }
            if(t==freeze) {
                auto& a=g[snap];
                a.visible=now;
                refresh->snapshot(commands,a.offset,a.count,snap+1,now);
                ++snap;
            }
            fill();
            if(end==never && !ready.empty()) return;
        }
        require(end!=never && end>=now,"GPU blocked without events");
        now=end;
    };
    while(finished<nb) {
        if(ready.empty() && published<std::min(finished+2,nb)) {
            auto& x=b[published];
            x.front=now;
            advance(now+g[2*published].front_fee);
            x.publish=now;
            ++published;
            fill();
            continue;
        }
        U wait_begin=now;
        if(ready.empty()) advance(never);
        U i=ready.front();
        ready.pop_front();
        auto& a=g[i];
        auto& x=b[i/2];
        if(mailbox)mailbox->ready(i+1);
        require(state[i%2].score(i+1),"early scoring");
        U start=now;
        if(!limit) {
            advance(now+a.pre);
        }
        if(refresh)refresh->launch(i+1,now);
        U core=now,base=busy();
        if(!limit) {
            double loss=limits.cost(1.-double(a.free)/a.busy);
            U end=core+a.free;
            do {
                advance(end);
                end=core+a.free+std::llround(loss*(busy()-base));
            } while(end>now);
            require(now>=core+a.free && now<=core+U(std::ceil(a.free/(1.-loss)))+1,"invalid GPU overlap");
        }
        U done=now,overlap=busy()-base;
        if(!limit) advance(now+a.post);
        log<<i/2<<','<<i%2<<','<<a.count<<','<<x.admit<<','<<x.front<<','<<x.publish<<','
           <<a.first<<','<<a.last<<','<<a.ready<<','<<start<<','<<core<<','<<done<<','<<now<<','
           <<start-wait_begin<<','<<overlap<<','<<slots<<','<<live<<'\n';
        log.flush();
        require(state[i%2].release(i+1),"incorrect score release");
        ++released;
        release_at[i%2]=now;
        if(mailbox)mailbox->scored(i+1);
        --slots;
        fill();
        if(limit || i%2) {
            if(finished+2<nb) b[finished+2].admit=now;
            ++finished;
        }
    }
    if(refresh) {
        require(snap==ng && released==ng,"incomplete snapshots");
        refresh->drain();
        std::ofstream physical;
        physical.exceptions(std::ios::badbit|std::ios::failbit);
        physical.open(out/"physical.u32",std::ios::binary);
        for(U i=0;i<total;++i)original[i]=commands[i].page();
        physical.write(reinterpret_cast<const char*>(original.data()),total*sizeof(original[0]));
        physical.close();
    }
    log.close();
    require(window.issued==total && window.returned==total,"undrained page credits");
    if(wire){
        bell_log.close();
        if(mailbox){consumed.close();mailbox->drain(total);}
        std::ofstream os;
        os.exceptions(std::ios::failbit|std::ios::badbit);
        os.open(out/"ack.u32",std::ios::binary);
        os.write(reinterpret_cast<const char*>(ack_order.data()),ack_order.size()*sizeof(ack_order[0]));
        os.close();
    }
    require(!live && !slots && acks.empty() && ack_count==total && busy()==total*limits.sink_ticks &&
            U(std::count(landed.begin(),landed.end(),true))==total,"unretired data");
    std::ofstream stats;
    stats.exceptions(std::ios::failbit|std::ios::badbit);
    stats.open(out/"stats.json");
    stats<<"{\"rep\":"<<rep<<",\"tr_us\":"<<tr<<",\"strict\":"<<strict<<",\"prefix\":"<<limit
         <<",\"pages\":"<<total<<",\"wall_ticks\":"<<now<<",\"rx_ticks\":"<<rx_ticks
         <<",\"peak_qd\":"<<peak_qd<<",\"peak_sink\":"<<peak_sink<<",\"peak_slots\":"<<peak_slots
         <<",\"core_busy_ps\":"<<core_busy<<",\"core_wait_ps\":"<<core_wait;
    if(wire)stats<<",\"gpu_sq\":true,\"live_bridge\":"<<(mailbox?"true":"false")
                 <<",\"bells\":"<<bells<<",\"cq_retired\":"<<window.returned;
    if(limits.enabled)
        stats<<",\"parallel\":"<<limits.parallel<<",\"issue_ps\":"<<limits.issue_ps
             <<",\"sink_ticks\":"<<limits.sink_ticks<<",\"loss_permille\":"<<limits.loss_permille
             <<",\"issue_1us\":"<<sent.us<<",\"issue_10us\":"<<sent.ten_us
             <<",\"ack_1us\":"<<acked.us<<",\"ack_10us\":"<<acked.ten_us;
    if(refresh)refresh->stats(stats,now);
    hbf.check(total,stats);
    stats<<"}\n";
    stats.close();
}
} // namespace hbf_eventlab

int main(int argc,char** argv) {
    using namespace hbf_eventlab;
    try {
        fs::path shared,image;
        std::string policy,nand_mode;
        if(argc>2 && std::string_view(argv[1])=="--nand") {
            nand_mode=argv[2];argc-=2;argv+=2;
            require(nand_mode=="independent" || nand_mode=="conservative" || nand_mode=="multiplane",
                    "unknown NAND mode");
        }
        fs::path plan;
        if(argc>3 && std::string_view(argv[1])=="--maintenance") {
            policy=argv[2];plan=argv[3];argc-=3;argv+=3;
            require(!policy.empty() && !plan.empty(),"missing maintenance input");
        }
        sg3::Limits limits;
        if(argc>5 && std::string_view(argv[1])=="--limits"){
            limits=sg3::Limits::parse(argv+2);
            argc-=5;argv+=5;
        }
        bool wire=argc>1 && std::string_view(argv[1])=="--gpu-sq";
        if(wire){--argc;++argv;}
        if(argc>3 && std::string_view(argv[1])=="--payload"){
            shared=argv[2];image=argv[3];argc-=3;argv+=3;wire=true;
        } else if(argc>2 && std::string_view(argv[1])=="--mailbox"){
            shared=argv[2];argc-=2;argv+=2;wire=true;
        }
        if(!nand_mode.empty()) {
            require(policy.empty() && wire && shared.empty() && limits.enabled,
                    "NAND requires --limits and immutable --gpu-sq");
            require(nand_mode!="multiplane" || limits.parallel==8,"multiplane requires all planes");
        }
        require(argc==6 || (argc==7 && shared.empty()),
                "usage: anns_sg3_replay [--nand independent|conservative|multiplane] [--maintenance MODE PLAN] [--limits PARALLEL ISSUE_PS SINK_TICKS LOSS_PERMILLE] [--gpu-sq | --mailbox FILE | --payload FILE IMAGE] INPUT_DIR REP TR_US STRICT OUT_DIR [PREFIX]");
        auto digit=[](std::string s,char low,char high){
            require(s.size()==1 && s[0]>=low && s[0]<=high,"invalid SG3 condition");
            return s[0]-'0';
        };
        digit(argv[2],'0','1');
        U prefix=0;
        if(argc==7) {
            std::string arg=argv[6];
            require(arg.find_first_not_of("0123456789")==std::string::npos && (prefix=std::stoull(arg))>0,"bad prefix");
        }
        run(argv[1],argv[2],digit(argv[3],'2','4'),digit(argv[4],'0','1'),argv[5],prefix,wire,shared,image,limits,policy,plan,nand_mode);
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
