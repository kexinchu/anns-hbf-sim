// Serialized physical-page copy on the same EventLab interface/configuration as rolling_page_server.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"

#include <iostream>
#include <optional>
#include <vector>

using namespace hbf_eventlab;
using U = std::uint64_t;
constexpr U page_bytes = 4096;
constexpr U stride = 2 * 2 * 16;
constexpr U destination_block = 32;

struct Counters {
    U senses = 0, erases = 0, programs = 0;
};

int main(int argc, char** argv) try {
    if (argc != 6) throw std::invalid_argument("expected pages warm-first-page read-ns program-ns erase-ns");
    const U pages = std::stoull(argv[1]), warm = std::stoull(argv[2]);
    if ((pages != 1 && pages != 4) || warm > 1) throw std::invalid_argument("bad scenario");
    Geometry geometry{2, 2, 16, 256, 64, 0};
    StaticDeviceDescription description(geometry, {4096, 8, false, true},
        {4096, Tick{100000000}, geometry.block_group_dlus()}, {2, {}});
    EventQueue events;
    ExecutionConfiguration config;
    config.media_timing.sense = Tick{1000 * std::stoull(argv[3])};
    config.media_timing.program = Tick{1000 * std::stoull(argv[4])};
    config.media_timing.erase = Tick{1000 * std::stoull(argv[5])};
    config.ucie.speed_grade = UcieSpeedGrade(1);
    config.core_bytes_per_ns = 16;
    config.read_dispatch.wait = Tick{0};
    config.ucie.accounting = LinkAccounting::PayloadV3;
    DeviceDriver device(description, config, events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0}, 2, geometry.channel_bytes(), page_bytes);
    HostConfiguration hc;
    hc.writes = WriteCommandMode::Burst4096;
    hc.hints = ReadHintMode::AllRegular;
    HostDriver host(device, events, mapping, hc);
    std::optional<U> finish;
    std::vector<DataToken> result;
    U next = 0, address = 0;
    bool measure = false;
    char op = 'I';
    U row = 0;
    Counters counts;
    device.set_trace([&](const DeviceTrace& e) {
        if (!measure || !e.target) return;
        const std::string_view kind = e.action;
        if (kind != "sense-issue" && kind != "erase-issue" && kind != "program-issue") return;
        const auto& p = *e.target;
        if (p.channel || p.die || p.bank || p.page != row ||
                p.block != (op == 'R' ? 0 : destination_block))
            throw std::logic_error("page operation at wrong physical location");
        if (kind == "sense-issue") ++counts.senses;
        if (kind == "erase-issue") ++counts.erases;
        if (kind == "program-issue") ++counts.programs;
    });
    host.set_completion_handler([&](const GlobalCompletion& c) {
        if (c.result.id.value != next || c.result.state != LogicalResult::Success || finish)
            throw std::logic_error("request completion mismatch");
        finish = c.at.value;
    });
    host.set_read_sector_handler([&](GlobalRequestId id, GlobalByteAddress a, DataToken value) {
        if (id.value != next || a.value < address || (a.value - address) % 64)
            throw std::logic_error("read address mismatch");
        auto& token = result.at((a.value - address) / 64);
        if (token.value || !value.value) throw std::logic_error("missing or repeated data sector");
        token = value;
    });
    host.start_incremental();
    auto run = [&](char operation, U block, U page, const std::vector<DataToken>& payload) {
        op = operation;
        row = page;
        address = (block * 256 + page) * stride * page_bytes;
        const U at = events.now().value;
        GlobalRequest request{GlobalRequestId{++next}, op == 'R' ? Op::Read : Op::Write,
                              GlobalByteAddress{address}, page_bytes, block + 1};
        if (op == 'W') request.write_payload = std::make_shared<const std::vector<DataToken>>(payload);
        result.assign(64, DataToken{});
        finish.reset();
        counts = {};
        request.not_before = Tick{at};
        host.submit(request);
        events.run();
        if (!finish || *finish < at || !device.activity().drained() || !host.activity().drained())
            throw std::logic_error("undrained request");
        if (measure)
            std::cout << op << ' ' << row << ' ' << at << ' ' << *finish << ' ' << counts.senses
                      << ' ' << counts.erases << ' ' << counts.programs << '\n';
        return result;
    };
    std::vector<std::vector<DataToken>> initial(pages);
    for (U i = 0; i < pages; ++i) {
        for (U j = 0; j < 64; ++j) initial[i].push_back(DataToken{1 + i * 64 + j});
        run('W', 0, i, initial[i]);
    }
    if (warm && run('R', 0, 0, {}) != initial[0]) throw std::logic_error("bad warmup");
    measure = true;
    for (U i = 0; i < pages; ++i) {
        auto bytes = run('R', 0, i, {});
        if (bytes != initial[i]) throw std::logic_error("source payload mismatch");
        run('W', destination_block, i, bytes);
    }
    measure = false;
    for (U i = 0; i < pages; ++i)
        if (run('R', destination_block, i, {}) != initial[i]) throw std::logic_error("copied payload mismatch");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
