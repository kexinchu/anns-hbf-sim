// Read-only whole-page arrivals into the normal incremental HostDriver.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>

using namespace hbf_eventlab;
using U = std::uint64_t;
constexpr U page_bytes = 4096;
constexpr U stride = 2 * 2 * 16;
constexpr U pages_per_block = 256;

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("supply one open-arrival input file");
    std::ifstream in(argv[1]);
    U input_page, arrival_ps;
    std::vector<std::pair<U, U>> requests;
    std::map<U, U> last_by_block;
    while (in >> input_page >> arrival_ps) {
        if (!requests.empty() && arrival_ps < requests.back().second) throw std::invalid_argument("nonmonotone arrival");
        requests.emplace_back(input_page, arrival_ps);
        U row = (input_page / stride) % pages_per_block;
        U base = input_page - row * stride;
        last_by_block[base] = std::max(last_by_block[base], row);
    }
    if (!in.eof() || requests.empty()) throw std::invalid_argument("invalid input");
    Geometry geometry{2, 2, 16, pages_per_block, 64, 0};
    StaticDeviceDescription desc(geometry, {4096, 8, false, true},
                                 {4096, Tick{100000000}, geometry.block_group_dlus()}, {2, {}});
    EventQueue events;
    ExecutionConfiguration config;
    config.media_timing.sense = Tick{2720000};
    config.media_timing.program = Tick{75000000};
    config.media_timing.erase = Tick{2000000000};
    config.ucie.speed_grade = UcieSpeedGrade(1);
    config.ucie.accounting = LinkAccounting::PayloadV3;
    config.core_bytes_per_ns = 16;
    config.read_dispatch.wait = Tick{0};
    bool measure = false;
    U core_transfers = 0, core_wait = 0, core_work = 0;
    config.core_observer = [&](ChannelId, std::uint32_t, Tick arrived, Tick issued, Tick done) {
        if (measure) { ++core_transfers; core_wait += issued.value - arrived.value; core_work += done.value - issued.value; }
    };
    DeviceDriver device(desc, config, events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0}, 2, geometry.channel_bytes(), page_bytes);
    HostConfiguration hc;
    hc.writes = WriteCommandMode::Burst4096;
    hc.hints = ReadHintMode::AllRegular;
    hc.max_logical_fragments = 32'000'000;
    HostDriver host(device, events, mapping, hc);
    U senses = 0, next = 0, issued = 0, origin = 0, first_read_id = 0;
    std::vector<U> completions(requests.size());
    device.set_trace([&](const DeviceTrace& event) {
        if (measure && std::string_view(event.action) == "sense-issue") ++senses;
    });
    host.set_completion_handler([&](const GlobalCompletion& c) {
        if (c.result.state != LogicalResult::Success) throw std::logic_error("bad read or initialization");
        if (measure) {
            U index = c.result.id.value - first_read_id;
            if (completions.at(index)) throw std::logic_error("duplicate completion");
            completions[index] = c.at.value - origin;
        }
    });
    host.start_incremental();
    for (const auto& [base, last] : last_by_block) {
        for (U row = 0; row <= last; ++row) {
            GlobalRequest request{GlobalRequestId{++next}, Op::Write,
                                  GlobalByteAddress{(base + row * stride) * page_bytes}, page_bytes, 1};
            request.not_before = events.now();
            host.submit(request);
            events.run();
        }
    }
    origin = events.now().value + 1000;
    first_read_id = next + 1;
    measure = true;
    for (U i = 0; i < requests.size(); ++i) {
        const auto [page, rel] = requests[i];
        events.schedule_at(Tick{origin + rel}, EventPhase::Arrival, [&, i, page, rel] {
            if (events.now().value != origin + rel) throw std::logic_error("missed open-loop arrival");
            GlobalRequest request{GlobalRequestId{first_read_id + i}, Op::Read,
                                  GlobalByteAddress{page * page_bytes}, page_bytes};
            request.not_before = events.now();
            request.expected_content = 1;
            host.submit(request);
            ++issued;
        });
    }
    events.run();
    if (!device.activity().drained() || !host.activity().drained() || issued != requests.size())
        throw std::logic_error("work did not drain");
    if (senses != requests.size() || core_transfers != senses)
        throw std::logic_error("expected one cold sense and one core transfer per unique page");
    for (U i = 0; i < completions.size(); ++i) {
        if (completions[i] <= requests[i].second) throw std::logic_error("missing completion");
        std::cout << i << ' ' << completions[i] << '\n';
    }
    std::cout << "COUNTERS " << senses << ' ' << core_transfers << ' ' << core_wait << ' ' << core_work << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
