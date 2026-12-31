// EventLab detailed read replay. Every clock edge and payload comes from the
// shared HostDriver/DeviceDriver. The producer owns only logical page QD.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include <bitset>
#include <charconv>
#include <iostream>
#include <map>
#include <numeric>
#include <algorithm>
#include <set>
#include <sstream>
#include <string_view>

using namespace hbf_eventlab;
namespace {
using U = std::uint64_t;
constexpr auto help = R"(Usage: hbf_detailed_read [options] < trace.tsv > events.jsonl
Each row is a decimal global page index, first 64B sector, and sector count.
--channels 16 --dies 4 --banks 16 --cores 1 --core-bytes-ns 16 --tr-ps 20000000
--mocs-supported 256 --mocs 256 --qd 64 --mode split|burst --burst-cap 0|1
--egress-entries 8 --egress-bytes 32768
--blocks 512 --planes 1 --serial-bank 0 --require-32g 0 --port-ids 16384
--sk-stages 0 --link-rate 188|192 --warm 0 --summary-only 0
--pace-ps 0 --timed 0 --producer-stride 0
--profile sk-hynix-3tb --anns-dlu 0 --preloaded 0
Profile defaults: 16 x 32 GiB, 16 banks x 8 planes/module, 2 us sense,
2 x 128 GB/s Core, 192 GB/s payload, 128 port IDs, MOCS 4096, burst, QD 20000.
Explicit options override defaults except profile geometry and fixed capacity.
--anns-dlu 1 maps sequential logical pages to the E037 bank-first layout.
--preloaded 1 selects a static, read-only symbolic NAND image. Cache starts cold.
Plane grouping uses bank = lane % (banks / planes) per die.
With --timed 1 append nondecreasing arrival_ps, relative to read start.
With --producer-stride 1 each producer issues its next request only on completion.
SK stages add assumed command, TSV propagation and pipelined ECC delays.
Default split uses 64B commands. Burst requires --burst-cap 1 and stays in one
4KiB page. Independent command IDs, finite per-channel MOCS, rolling page QD.
Normal read-only replay after ordered initialization, symbolic 64B tokens,
Grade 3 effective payload link. Timings and parallelism are scenario inputs.
No reset, ECC errors, simultaneous user writes, or end-to-end ANNS timing in this CLI.
)";
U number(std::string_view s) {
    U n{};
    auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=std::errc{} || r.ptr!=s.end()) throw std::invalid_argument("expected decimal integer");
    return n;
}
struct Options {
    std::map<std::string,U> opts{{"--channels",16},{"--dies",4},{"--banks",16},{"--cores",1},
        {"--core-bytes-ns",16},{"--tr-ps",20000000},{"--mocs-supported",256},{"--mocs",256},
        {"--blocks",512},{"--planes",1},{"--serial-bank",0},{"--require-32g",0},
        {"--port-ids",16384},{"--sk-stages",0},{"--link-rate",188},{"--warm",0},
        {"--summary-only",0},{"--pace-ps",0},{"--timed",0},{"--producer-stride",0},
        {"--qd",64},{"--burst-cap",0},{"--egress-entries",8},{"--egress-bytes",32768}};
    bool burst=false,profile=false;
    explicit Options(int argc,char** argv) {
        // Parse the preset first so explicit options are order independent.
        for(int i=1;i+1<argc;i+=2) if(std::string_view(argv[i])=="--profile") {
            if(std::string_view(argv[i+1])!="sk-hynix-3tb")
                throw std::invalid_argument("unknown detailed read profile");
            profile=true;
            burst=true;
            for(const auto& [key,v]:std::map<std::string,U>{
                {"--banks",32},{"--planes",8},{"--blocks",256},{"--require-32g",1},
                {"--cores",2},{"--core-bytes-ns",128},{"--tr-ps",2000000},
                {"--port-ids",128},{"--mocs",4096},{"--mocs-supported",4096},
                {"--sk-stages",1},{"--link-rate",192},{"--qd",20000},{"--burst-cap",1}})
                opts.at(key)=v;
        }
        opts.emplace("--anns-dlu",0);
        opts.emplace("--preloaded",0);
        std::set<std::string> seen;
        for(int i=1;i<argc;i+=2) {
            std::string k=argv[i];
            if(i+1==argc || !seen.insert(k).second) throw std::invalid_argument("missing or repeated option "+k);
            std::string v=argv[i+1];
            if(k=="--profile") continue;
            if(k=="--mode") {
                if(v!="burst" && v!="split") throw std::invalid_argument("mode must be split or burst");
                burst=v=="burst";
            } else {
                if(!opts.count(k)) throw std::invalid_argument("unknown option "+k);
                opts.at(k)=number(v);
            }
        }
        if(opts.at("--burst-cap")>1 || (burst && !opts.at("--burst-cap")))
            throw std::invalid_argument("read burst requires --burst-cap 1");
        const std::set<std::string> flags={"--serial-bank","--require-32g","--sk-stages",
            "--warm","--summary-only","--timed","--producer-stride","--burst-cap","--anns-dlu","--preloaded"};
        for(auto& [k,v]:opts) {
            if(flags.count(k)) {
                if(v>1) throw std::invalid_argument("expected 0/1 "+k);
            } else if(k!="--pace-ps" && !v) throw std::invalid_argument("expected positive "+k);
        }
        if(get("--banks")%get("--planes") || get("--port-ids")>16384)
            throw std::invalid_argument("invalid plane grouping or one-port outstanding limit");
        if((profile || get("--anns-dlu")) &&
           (get("--dies")!=4 || get("--banks")!=32 || get("--planes")!=8 || get("--blocks")!=256))
            throw std::invalid_argument("SK layout requires 4 dies x 32 lanes x 256 blocks with 8 planes");
        if(profile && !get("--require-32g"))
            throw std::invalid_argument("SK profile requires fixed module capacity");
        if(get("--timed") && opts.at("--pace-ps"))
            throw std::invalid_argument("choose one arrival source");
        if(get("--producer-stride") && (get("--timed") || opts.at("--pace-ps")))
            throw std::invalid_argument("producer-stride is closed loop");
    }
    std::uint32_t get(const std::string& k) const {
        const auto v=opts.at(k);
        if(v>UINT32_MAX) throw std::invalid_argument("option out of range "+k);
        return static_cast<std::uint32_t>(v);
    }
};
struct Range {
    U page,first,count,arrival=0,logical_page=0;
    U address() const { return page*dlu_bytes+first*host_unit_bytes; }
};
using Fields=std::initializer_list<std::pair<const char*,U>>;
bool suppress_events=false;
void log_event(std::string_view kind,Fields fields) {
    if(suppress_events && kind!="summary") return;
    std::cout<<"{\"kind\":\""<<kind<<'"';
    for(auto [k,v]:fields) std::cout<<",\""<<k<<"\":"<<v;
    std::cout<<"}\n";
}
std::vector<Range> read_trace(const Geometry& g,const Options& options) {
    std::string line;
    std::vector<Range> ranges;
    while(std::getline(std::cin,line)) {
        std::istringstream in(line);
        std::string a,b,c,d,extra;
        if(!(in>>a>>b>>c) || (options.get("--timed") && !(in>>d)) || in>>extra)
            throw std::invalid_argument("expected page first64 count64 [arrival_ps]");
        Range r{number(a),number(b),number(c),d.empty()?checked_mul(ranges.size(),options.opts.at("--pace-ps")):number(d)};
        if(!ranges.empty() && r.arrival<ranges.back().arrival)
            throw std::invalid_argument("arrival order");
        if(r.page>=g.channel_dlus()*g.host_channels || r.first>=64 || !r.count || r.count>64-r.first)
            throw std::invalid_argument("invalid page or sector range");
        r.logical_page=r.page;
        if(options.get("--anns-dlu")) {
            const U ch=r.page%g.host_channels,x=r.page/g.host_channels;
            const U bank=x%16,die=bank%4,plane=x/16%8,lane=bank/4+4*plane;
            r.page=(x/128*128+die*32+lane)*g.host_channels+ch;
        }
        ranges.push_back(r);
    }
    if(ranges.empty() || std::cin.bad()) throw std::invalid_argument("empty or unreadable trace");
    return ranges;
}
// Program only the required block prefixes, through normal 4KiB Host writes.
// The optional read-only image skips this entire write phase before measurement.
U initialize(const std::vector<Range>& ranges,const Geometry& g,DeviceDriver& dev,EventQueue& events,
             const RoundRobinInterleaver& mapping,const HostConfiguration& hc) {
    const auto stride=g.host_channels*g.lanes();
    std::map<U,U> blocks;
    for(auto& r:ranges) {
        const auto base=r.page-((r.page/stride)%g.pages_per_block)*stride;
        blocks[base]=std::max(blocks[base],r.page);
    }
    U written=0;
    for(auto [base,last]:blocks) {
        HostDriver host(dev,events,mapping,hc);
        host.start_incremental();
        std::vector<GlobalRequest> batch;
        for(U page=base;page<=last;page+=stride) {
            GlobalRequest r{GlobalRequestId{++written},Op::Write,GlobalByteAddress{page*dlu_bytes},dlu_bytes,7};
            auto data=std::make_shared<std::vector<DataToken>>();
            for(U i=0;i<64;++i) data->push_back(DataToken{page*64+i+1});
            r.write_payload=data;
            r.not_before=events.now();
            batch.push_back(r);
        }
        host.submit(batch);
        events.run();
        if(!host.workload_success() || !host.activity().drained() || !dev.activity().drained())
            throw std::runtime_error("ordered initialization failed or did not drain");
    }
    return written;
}
void run(const Options& o) {
    Geometry g{o.get("--channels"),o.get("--dies"),o.get("--banks"),256,o.get("--blocks"),0};
    if(o.get("--require-32g") && g.channel_bytes()!=(32ULL<<30))
        throw std::invalid_argument("SG3 capacity check requires 32 GiB per module");
    suppress_events=o.get("--summary-only");
    const auto mocs=o.get("--mocs"),support=o.get("--mocs-supported"),qd=o.get("--qd"),cores=o.get("--cores");
    const bool cap=o.get("--burst-cap")!=0;
    StaticDeviceDescription desc(g,{support,8,cap,true},{mocs,Tick{100000000},g.block_group_dlus()},{cores,{}});
    auto ranges=read_trace(g,o);
    EventQueue events;
    ExecutionConfiguration c;
    c.static_read_image=o.get("--preloaded");
    c.enable_read_burst=cap;
    c.ucie.speed_grade=UcieSpeedGrade::Grade3;
    c.ucie.accounting=LinkAccounting::PayloadV3;
    c.media_timing.sense=Tick{o.opts.at("--tr-ps")};
    c.core_bytes_per_ns=o.get("--core-bytes-ns");
    c.ucie.sg3_payload_rate=o.get("--link-rate");
    if(o.get("--serial-bank")) c.arbitration_banks_per_die=g.banks_per_die/o.get("--planes");
    if(o.get("--sk-stages")) {
        // Zhang et al. III-C: about 23 ns total command, 34 ns TSV at 128 GB/s,
        // 100 ns ECC and about 24 ns data out. Each transfer still pays its
        // own actual serialization. Pipelined delays do not occupy the link.
        c.ucie.overhead.request_fixed_latency=Tick{23000};
        c.ucie.overhead.response_fixed_latency=Tick{3000};
        c.core_propagation=Tick{2000};
        c.read_decode=Tick{100000};
    }
    c.buffers.egress={o.get("--egress-entries"),o.get("--egress-bytes")};
    c.read_dispatch.wait=Tick{0};
    U start=0,last_media=0,pending_attempt=0,beats=0;
    bool measuring=false;
    std::map<U,U> senses;
    U first_sense=UINT64_MAX,last_sense=0,active=0,peak_sense=0,completed_media=0;
    U core_wait=0,core_busy=0,peak_port=0,first_response=UINT64_MAX,last_response=0;
    std::map<std::pair<ChannelId,std::uint32_t>,U> core_end;
    std::vector<U> credits(g.host_channels),link_end(g.host_channels),link_busy(g.host_channels);
    std::vector<U> accepted_live(g.host_channels);
    U peak_accepted=0,decodes=0;
    const auto sk=o.get("--sk-stages");
    const auto port_limit=o.get("--port-ids");
    c.core_observer=[&](ChannelId ch,std::uint32_t bus,Tick a,Tick b,Tick e) {
        if(!measuring) return;
        auto& previous=core_end[{ch,bus}];
        if(b.value<std::max(a.value,previous) || e.value<=b.value) throw std::logic_error("Core overlap");
        previous=e.value;
        core_wait+=b.value-a.value;
        core_busy+=e.value-b.value;
        log_event("core",{{"ticket",last_media},{"ch",ch},{"bus",bus},{"at_ps",a.value-start},
                          {"start_ps",b.value-start},{"end_ps",e.value-start},{"bytes",dlu_bytes}});
    };
    c.beat_observer=[&](ChannelId ch,U attempt,std::uint32_t i,DataToken token,Tick at) {
        if(!measuring) return;
        ++beats;
        log_event("beat",{{"attempt",attempt},{"ch",ch},{"index",i},{"token",token.value},{"at_ps",at.value-start}});
    };
    DeviceDriver dev(desc,c,events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0},g.host_channels,g.channel_bytes(),dlu_bytes);
    HostConfiguration hc;
    hc.writes=WriteCommandMode::Burst4096;
    hc.hints=ReadHintMode::AllRegular;
    hc.read_burst=o.burst;
    hc.bound_read_ids=true;
    hc.port_read_limit=port_limit;
    hc.max_logical_fragments=0;
    HostDriver host(dev,events,mapping,hc);
    std::map<U,std::bitset<64>> seen;
    U done=0,next=0,peak=0,bytes=0,commands=0;
    auto issue=[&](U index){
        const auto& r=ranges.at(index);
        const U id=index+1;
        GlobalRequest req{GlobalRequestId{id},Op::Read,GlobalByteAddress{r.address()},r.count*host_unit_bytes};
        req.not_before=Tick{std::max(events.now().value,checked_add(start,r.arrival))};
        if(!seen.emplace(id,std::bitset<64>{}).second) throw std::logic_error("duplicate request");
        peak=std::max<U>(peak,seen.size());
        if(o.get("--anns-dlu"))
            log_event("submit",{{"id",id},{"page",r.page},{"logical_page",r.logical_page},{"first64",r.first},{"count64",r.count},{"not_before_ps",req.not_before.value-start},{"at_ps",events.now().value-start}});
        else
            log_event("submit",{{"id",id},{"page",r.page},{"first64",r.first},{"count64",r.count},{"not_before_ps",req.not_before.value-start},{"at_ps",events.now().value-start}});
        host.submit(req);
    };
    host.set_read_sector_handler([&](GlobalRequestId id,GlobalByteAddress a,DataToken token){
        const auto& r=ranges.at(id.value-1);
        auto& mask=seen.at(id.value);
        const U i=(a.value-r.address())/host_unit_bytes;
        if(a.value%64 || i>=r.count || mask.test(i) || token.value!=a.value/64+1)
            throw std::logic_error("wrong, duplicated or unexpected received sector");
        mask.set(i);
        bytes+=host_unit_bytes;
        log_event("sector",{{"id",id.value},{"addr",a.value},{"token",token.value},{"at_ps",events.now().value-start}});
    });
    host.set_completion_handler([&](const GlobalCompletion& x) {
        const U id=x.result.id.value;
        if(x.result.state!=LogicalResult::Success || seen.at(id).count()!=ranges.at(id-1).count)
            throw std::runtime_error("unsuccessful or early logical completion");
        seen.erase(id);
        ++done;
        log_event("complete",{{"id",id},{"at_ps",x.at.value-start}});
        if(o.get("--producer-stride")) {
            if(id-1+qd<ranges.size()) issue(id-1+qd);
        } else if(next<ranges.size()) issue(next++);
    });
    const auto written=c.static_read_image?0:initialize(ranges,g,dev,events,mapping,hc);
    U warmed=0;
    if(o.get("--warm")) {
        // Touch each distinct page through the real read path and require
        // that the complete working set fits the two FIFO slots per lane.
        std::set<U> unique;
        std::map<U,U> occupancy;
        HostDriver preheat(dev,events,mapping,hc);
        preheat.start_incremental();
        for(const auto& r:ranges) if(unique.insert(r.page).second) {
            if(++occupancy[r.page%(g.host_channels*g.lanes())]>2)
                throw std::invalid_argument("warm set exceeds two pages per plane lane");
            GlobalRequest req{GlobalRequestId{++warmed},Op::Read,GlobalByteAddress{r.page*dlu_bytes},host_unit_bytes};
            req.not_before=events.now();
            preheat.submit(req); events.run();
        }
        if(!preheat.workload_success() || !preheat.activity().drained() || !dev.activity().drained())
            throw std::runtime_error("warm-up failed");
    }
    const auto baseline=dev.statistics();
    std::cout<<"{\"kind\":\"config\",\"mode\":\""<<(o.burst?"burst":"split")<<"\"";
    if(o.profile) std::cout<<",\"profile\":\"sk-hynix-3tb\"";
    for(const auto& [key,v]:o.opts) {
        if(!o.profile && !v && (key=="--anns-dlu" || key=="--preloaded")) continue;
        auto k=key.substr(2);
        std::replace(k.begin(),k.end(),'-','_');
        std::cout<<",\""<<k<<"\":"<<v;
    }
    std::cout<<",\"link_bytes_ns\":"<<c.ucie.effective_gbytes_per_second()
             <<",\"response_fixed_ps\":"<<c.ucie.overhead.response_fixed_latency.value
             <<",\"request_ps\":"<<c.ucie.transfer(0,c.ucie.overhead.request_control_bytes).value+c.ucie.overhead.request_fixed_latency.value
             <<",\"core_propagation_ps\":"<<c.core_propagation.value<<",\"decode_ps\":"<<c.read_decode.value
             <<",\"capacity_bytes\":"<<g.channel_bytes()*g.host_channels<<",\"warmed_pages\":"<<warmed
             <<",\"cache_bytes\":"<<g.host_channels*g.lanes()*2*dlu_bytes
             <<",\"arbitration_banks\":"<<g.host_channels*g.lanes()/(o.get("--serial-bank")?o.get("--planes"):1)
             <<",\"cache_access_ps\":"<<c.media_timing.cache_access.value
             <<",\"pages_per_block\":256,\"blocks_per_bank\":"<<g.blocks_per_bank<<",\"initialized_pages\":"<<written
             <<",\"physical_banks\":"<<g.host_channels*g.lanes()<<"}\n";
    std::map<U,HostTrace> pending;
    std::map<U,U> accepted,responses;
    auto log_command=[&](std::string_view k,const HostTrace& t){
        log_event(k,{{"id",t.parent.value},{"cmd",t.command.value},{"attempt",t.attempt.value},
                     {"ch",t.block.channel},{"axi",t.axi},{"addr",t.global.value},{"bytes",t.bytes},{"at_ps",t.at.value-start}});
    };
    host.set_trace([&](const HostTrace& t){
        std::string_view k=t.action;
        if(k=="accepted") {
            if(accepted.at(t.attempt.value)!=t.at.value) throw std::logic_error("acceptance notice time");
            accepted.erase(t.attempt.value);
            return;
        }
        if(k=="handoff") {
            ++commands;
            pending.emplace(t.attempt.value,t);
            auto n=++credits.at(t.block.channel);
            if(n>port_limit || n>mocs) throw std::logic_error("credit overrun");
            peak_port=std::max(peak_port,n);
        }
        if(k=="response") {
            if(!credits.at(t.block.channel)--) throw std::logic_error("credit underflow");
            last_response=t.at.value-start;
        }
        if(k=="handoff" || k=="response") log_command(k,t);
    });
    dev.set_trace([&](const DeviceTrace& t){
        std::string_view k=t.action;
        if(k=="accepted") {
            peak_accepted=std::max(peak_accepted,++accepted_live.at(t.channel));
            auto h=pending.at(t.identity);
            responses.emplace(t.identity,h.parent.value);
            h.at=t.at;
            log_command(k,h);
            accepted.emplace(t.identity,t.at.value);
            pending.erase(t.identity);
        }
        if(k=="sense-attempt") pending_attempt=t.identity;
        if(k=="sense-issue") {
            if(!senses.emplace(t.identity,pending_attempt).second) throw std::logic_error("ticket reused");
            peak_sense=std::max(peak_sense,++active);
            first_sense=std::min(first_sense,t.at.value-start);
        }
        if(k=="sense-media-finish") {
            last_media=t.identity;
            ++completed_media;
            if(!active--) throw std::logic_error("sense underflow");
            last_sense=t.at.value-start;
        }
        if(k=="decode-ready") ++decodes;
        if(k=="response-issue") {
            first_response=std::min(first_response,t.at.value-start);
            auto& end=link_end.at(t.channel);
            if(t.at.value<end) throw std::logic_error("response overlap");
            const U n=o.burst?ranges.at(responses.at(t.identity)-1).count*host_unit_bytes:host_unit_bytes;
            const auto ps=c.ucie.transfer(n,c.ucie.overhead.response_control_bytes).value;
            end=t.at.value+ps; link_busy.at(t.channel)+=ps;
        }
        if(k=="delivered") {
            if(!accepted_live.at(t.channel)--) throw std::logic_error("admission underflow");
            responses.erase(t.identity);
        }
        if(k=="sense-issue" || k=="sense-media-finish" || k=="sense-finish") {
            const auto& p=t.target.value();
            log_event(k,{{"ticket",t.identity},{"attempt",senses.at(t.identity)},{"ch",p.channel},{"die",p.die},
                         {"bank",p.bank},{"block",p.block},{"row",p.page},{"at_ps",t.at.value-start}});
        }
        if(k=="decode-start" || k=="decode-ready" || k=="cache-hit" || k=="egress-ready" || k=="response-issue" || k=="delivered")
            log_event(k,{{"attempt",t.identity},{"ch",t.channel},{"at_ps",t.at.value-start},
                         {"egress_bytes",dev.egress(t.channel).bytes()},{"egress_entries",dev.egress(t.channel).entries()}});
    });
    host.start_incremental();
    start=events.now().value;
    measuring=true;
    while(next<qd && next<ranges.size()) issue(next++);
    events.run();
    auto sum=[](const auto& xs){return std::accumulate(xs.begin(),xs.end(),U{});};
    const U hits=dev.statistics().cache_hits-baseline.cache_hits;
    if(!host.workload_success() || !host.activity().drained() || !dev.activity().drained() ||
       sum(credits) || sum(accepted_live) || !responses.empty() || active || completed_media!=senses.size() ||
       (warmed && completed_media) || (sk && decodes!=commands) ||
       done!=ranges.size() || !seen.empty() || !pending.empty() || !accepted.empty() || beats*host_unit_bytes!=bytes ||
       senses.size()!=dev.statistics().senses-baseline.senses || commands!=senses.size()+hits)
        throw std::logic_error("read accounting mismatch or simulation did not drain");
    log_event("summary",{{"elapsed_ps",events.now().value-start},{"requests",done},{"commands",commands},
                         {"senses",senses.size()},{"cache_hits",hits},{"useful_bytes",bytes},
                         {"first_sense_ps",completed_media?first_sense:0},{"last_sense_ps",last_sense},
                         {"first_response_issue_ps",first_response},{"last_response_ps",last_response},
                         {"peak_sensing",peak_sense},{"core_wait_ps",core_wait},{"core_busy_ps",core_busy},
                         {"peak_port",peak_port},{"peak_accepted",peak_accepted},{"decodes",decodes},
                         {"link_busy_ps",sum(link_busy)},{"max_link_ps",*std::max_element(link_busy.begin(),link_busy.end())},
                         {"beats",beats},{"peak_qd",peak},{"drained",1}});
}
} // namespace
int main(int argc,char **argv) {
    try {
        std::ios::sync_with_stdio(false);
        if(argc==2 && std::string_view(argv[1])=="--help") {std::cout<<help;return 0;}
        run(Options(argc,argv));
    } catch(const std::exception& e) { std::cerr<<"hbf_detailed_read: "<<e.what()<<'\n';return 1; }
}
