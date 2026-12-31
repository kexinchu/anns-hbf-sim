// Completion-driven replay of CUDA cache-set miss streams on real EventLab APIs.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "strict_decimal.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <iostream>
#include <numeric>

using namespace hbf_eventlab;
using U = std::uint64_t;
constexpr U page_bytes = 4096;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
U number(U limit) {
    std::string s;
    require(bool(std::cin >> s), "truncated CUDA trace");
    return strict_decimal(s, limit);
}
struct Fill { U page, service_after; };
struct Warp {
    U first, next = 0;
    std::vector<Fill> fills;
    bool inflight = false;
};

int main(int argc, char** argv) try {
    require(argc == 3 || argc == 4, "usage: hbf_page_replay sense_ps|instant page_qd [unique-fifo|unique-bank|unique-longest] < trace");
    const std::string_view policy = argc == 4 ? argv[3] : "direct";
    require(policy == "direct" || policy == "unique-fifo" ||
            policy == "unique-bank" || policy == "unique-longest", "unknown page policy");
    const bool instant = std::string_view(argv[1]) == "instant";
    const U sense = instant ? 1 : strict_decimal(argv[1], 1'000'000'000);
    const U qd = strict_decimal(argv[2], 64);
    require(sense && qd, "sense and QD must be positive");
    const U pages = number(8192), sets = number(64);
    const U sort = number(1'000'000'000), tail = number(1'000'000'000);
    const U gpu_only = number(1'000'000'000);
    require(sets && pages && qd <= sets, "invalid image, sets or QD");
    std::vector<Warp> warps(sets);
    std::vector<bool> assigned(pages);
    U critical = 0, expected = 0;
    for (U s = 0; s < sets; ++s) {
        auto& w = warps[s];
        const U count = number(2048);
        U t = w.first = number(gpu_only);
        for (U i = 0; i < count; ++i) {
            Fill fill{number(pages-1), number(gpu_only)};
            if (policy == "direct") require(fill.page % sets == s, "wrong owner set");
            else {
                require(!assigned[fill.page], "duplicate fill in unique page plan");
                assigned[fill.page] = true;
            }
            w.fills.push_back(fill);
            t += fill.service_after;
        }
        critical = std::max(critical, t);
        expected += count;
    }
    std::string extra;
    require(!(std::cin >> extra) && std::cin.eof() && expected && critical+sort+tail==gpu_only,
            "invalid GPU critical path or trailing input");

    // Same 4 KiB interleave, geometry, core transfer and UCIe accounting as rolling_page_server.
    Geometry g{2,1,16,256,64,0};
    StaticDeviceDescription desc(g,{4096,8,false,true},{4096,Tick{100000000},g.block_group_dlus()});
    EventQueue events;
    ExecutionConfiguration cfg;
    cfg.core_bytes_per_ns = 16;
    cfg.read_dispatch.wait = Tick{0};
    cfg.ucie.accounting = LinkAccounting::PayloadV3;
    cfg.media_timing.sense = Tick{sense};
    DeviceDriver device(desc,cfg,events);
    RoundRobinInterleaver map(GlobalByteAddress{0},g.host_channels,g.channel_bytes(),page_bytes);
    HostConfiguration hc;
    hc.writes = WriteCommandMode::Burst4096;
    hc.hints = ReadHintMode::AllRegular;
    HostDriver host(device,events,map,hc);
    bool initializing = true;
    std::deque<U> ready;
    std::map<U,U> owner;
    std::array<unsigned,32> active_bank{};
    U next_id=0, peak=0, completed=0, last_warp=0, warps_done=0;
    std::function<void()> pump;
    std::function<void(U)> arrive = [&](U s) {
        if (warps[s].next == warps[s].fills.size()) {
            last_warp = std::max(last_warp,events.now().value);
            ++warps_done;
        } else {
            ready.push_back(s);
            pump();
        }
    };
    auto complete = [&](U id) {
        const U s = owner.at(id);
        owner.erase(id);
        auto& w = warps[s];
        require(w.inflight && w.next < w.fills.size(), "duplicate completion");
        --active_bank[w.fills[w.next].page % active_bank.size()];
        w.inflight = false;
        ++completed;
        const auto gap = w.fills[w.next++].service_after;
        // This warp consumes its local landing page before it can request another.
        events.schedule_at(Tick{events.now().value+gap}, EventPhase::Arrival, [&,s]{arrive(s);});
        pump();
    };
    pump = [&] {
        while (owner.size() < qd && !ready.empty()) {
            auto chosen = ready.begin();
            if (policy == "unique-bank" || policy == "unique-longest") {
                // The 4 KiB stripe alternates two channels and then 16 banks.
                auto priority = [&](U worker) {
                    const auto& w = warps[worker];
                    const U bank = w.fills[w.next].page % active_bank.size();
                    if (policy == "unique-bank") return U(active_bank[bank]);
                    return ~U(w.fills.size()-w.next);
                };
                chosen = std::min_element(ready.begin(),ready.end(),
                    [&](U a,U b){return priority(a)<priority(b);});
            }
            const U s = *chosen;
            ready.erase(chosen);
            auto& w = warps[s];
            require(!w.inflight && w.next < w.fills.size(), "reused occupied cache set");
            const U id = ++next_id;
            owner.emplace(id,s);
            w.inflight = true;
            ++active_bank[w.fills[w.next].page % active_bank.size()];
            peak = std::max<U>(peak,owner.size());
            if (instant) {
                events.schedule_at(events.now(),EventPhase::Completion,[&,id]{complete(id);});
            } else {
                GlobalRequest r{GlobalRequestId{id},Op::Read,
                    GlobalByteAddress{w.fills[w.next].page*page_bytes}, page_bytes};
                r.not_before = Tick{events.now().value+1};
                r.expected_content = 1;
                host.submit(r);
            }
        }
    };
    host.set_completion_handler([&](const GlobalCompletion& c) {
        require(c.result.state == LogicalResult::Success, "unsuccessful HBF request");
        if (!initializing) complete(c.result.id.value);
    });
    host.start_incremental();
    if (!instant) {
        for (U p=0; p<pages; ++p) {
            GlobalRequest w{GlobalRequestId{++next_id}, Op::Write,GlobalByteAddress{p*page_bytes},page_bytes,1};
            w.not_before = Tick{events.now().value+1};
            host.submit(w);
            events.run();
        }
        require(host.workload_success(), "initial page programming failed");
    }
    const U origin=events.now().value;
    const auto before=device.statistics();
    initializing=false;
    for (U s=0;s<sets;++s)
        events.schedule_at(Tick{origin+sort+warps[s].first},EventPhase::Arrival,[&,s]{arrive(s);});
    events.run();
    const U e2e=last_warp-origin+tail;
    const U responses=device.statistics().delivered-before.delivered;
    require(expected==completed && ready.empty() && owner.empty() && warps_done==sets &&
            host.activity().drained() && device.activity().drained(), "incomplete replay");
    require(instant ? e2e==gpu_only : responses==completed*64 && e2e>=gpu_only,
            "GPU envelope or HBF response conservation failed");
    std::cout << e2e << ' ' << completed << ' ' << peak << ' ' << responses << ' '
              << device.statistics().senses-before.senses << '\n';
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
