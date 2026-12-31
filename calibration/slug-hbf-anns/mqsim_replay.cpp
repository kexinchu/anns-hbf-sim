#include <hbfsim/mqsim_online.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool valid, const char* what) {
    if (!valid) throw std::runtime_error(what);
}
}

// One input line is a causal search frontier: query ID, frontier ordinal,
// followed by distinct 4 KiB logical pages in the original offered order.
int main(int argc, char** argv) {
    if (argc != 7) return 2;
    auto profile = hbfsim::load_profile(argv[1]);
    const unsigned width = std::stoul(argv[3]);
    const std::uint64_t read_ns = std::stoull(argv[4]);
    require(width > 0 && width <= 64 && read_ns > 0, "invalid wave or media latency");
    profile.capacity_bytes = 1ULL << 30;
    profile.page_bytes = 4096;
    profile.channels = 16;
    profile.dies_per_channel = 1;
    profile.planes_per_die = 16;
    profile.pages_per_block = 256;
    profile.queue_depth = width;
    profile.channel_transfer_rate_mtps = std::stoul(argv[5]);
    profile.channel_width_bits = std::stoul(argv[6]);
    profile.hbm_cache_bytes = 0;
    profile.read_latency_ns = profile.page_read_latency_lsb_ns =
        profile.page_read_latency_csb_ns = profile.page_read_latency_msb_ns =
        profile.page_read_latency_tsb_ns = read_ns;
    profile.program_latency_ns = profile.page_program_latency_lsb_ns =
        profile.page_program_latency_csb_ns = profile.page_program_latency_msb_ns =
        profile.page_program_latency_tsb_ns = 75000;
    hbfsim::ucie::HbfBankLayout layout; // 16 channels, 1 die/channel, 16 banks/die.
    hbfsim::MqsimOnlineEngine media(profile, layout);
    media.enable_observations();
    std::ifstream input(argv[2]);
    require(bool(input), "missing frontier file");
    std::uint64_t next_id = 0, clock = 0;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        unsigned query, group;
        require(bool(fields >> query >> group), "bad query frontier");
        std::vector<std::uint64_t> pages;
        std::uint64_t page;
        while (fields >> page) pages.push_back(page);
        require(!pages.empty() && fields.eof(), "invalid page list");
        const auto start = clock;
        std::uint64_t last_raw = start;
        std::uint64_t proofs = 0, sensed_ns = 0, bounded_extra = 0;
        for (std::size_t begin = 0; begin < pages.size(); begin += width) {
            std::map<std::uint64_t, std::uint64_t> outstanding;
            for (std::size_t i = begin; i < std::min(pages.size(), begin + width); ++i) {
                auto id = ++next_id;
                auto address = pages[i] * profile.page_bytes;
                auto bank = media.inspect_read_bank(address);
                require(bank.host_channel == pages[i] % 16 && bank.core_die == 0 &&
                            bank.bank == (pages[i] / 16) % 16, "native HBF routing mismatch");
                media.expect_native_read(id, address, bank);
                hbfsim::HbfRequest req{.request_id=id, .sequence=id, .arrival_ns=clock,
                    .logical_address=address, .bytes=profile.page_bytes, .range_id=1,
                    .operation=static_cast<std::uint32_t>(hbfsim::RequestOperation::Read), .page_generation=1};
                media.submit(req);
                outstanding.emplace(id, pages[i]);
            }
            std::size_t raw_count = 0;
            while (!outstanding.empty()) {
                auto completion = media.run_next_completion();
                require(completion && completion->status == static_cast<unsigned>(hbfsim::RequestStatus::Ready),
                        "missing or unsuccessful native completion");
                auto id = completion->request_id;
                auto p = outstanding.at(id);
                auto proof = media.finish_native_read(id);
                require(!proof.observer_failed && proof.logical_page_match && proof.bank_match &&
                            proof.observed_logical_page == p && proof.observed_media_bytes == 4096 &&
                            proof.issued_commands == 1 &&
                            std::all_of(proof.phase_events.begin(), proof.phase_events.end(),
                                        [](auto count) { return count == 1; }), "invalid NAND read proof");
                require(proof.last_media_end_ns >= proof.first_media_begin_ns, "negative media interval");
                sensed_ns += proof.last_media_end_ns - proof.first_media_begin_ns;
                ++proofs;
                clock = std::max(clock, completion->modeled_completion_ns);
                outstanding.erase(id);
                for (const auto& obs : media.take_observations()) {
                    if (obs.kind != hbfsim::MqsimEventKind::Completion) continue;
                    require(obs.modeled_completion_ns >= obs.time_ns, "invalid bandwidth bound");
                    bounded_extra += obs.modeled_completion_ns - obs.time_ns;
                    last_raw = std::max(last_raw, obs.time_ns);
                    ++raw_count;
                }
            }
            require(raw_count == std::min<std::size_t>(width, pages.size()-begin) && media.pending() == 0,
                    "wave completed without all native callbacks");
        }
        std::cout << query << ' ' << group << ' ' << proofs << ' ' << clock-start << ' '
                  << last_raw-start << ' ' << sensed_ns << ' ' << bounded_extra << '\n';
    }
    return 0;
}
