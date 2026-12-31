// EventLab/HBXim page service with completion-driven refill and subpage reads.
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "online_hbm.hpp"
#include "sg3_profile.hpp"
#include "sg3_read_service.hpp"
#include "hbf_refresh_pool.hpp"
#include "hbf_retention_calendar.hpp"
#include "hbf_thermal_feedback.hpp"
#include "hbf_page_io_gate.hpp"
#include "hbf_wordline_disturb.hpp"
#include "strict_decimal.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>

using namespace hbf_eventlab;
using U = std::uint64_t;
constexpr U page_size = 4096, default_user_pages = 524288;
constexpr U ocp_exported_pages = (512ULL << 30) / page_size;

void require(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

struct Request {
    U address, size;
    std::optional<U> group;
};

struct BlockState {
    U last = 0, reads = 0, reserved = 0, generation = 0, content = 1;
    U physical = 0, demand_limit = 0;
    bool disturb_due = false, retention_due = false, health_due = false, wordline_due = false;
    U supplementary_reads = 0;
    // A failed refresh leaves the original map authoritative. With no external
    // backup, admit no further reads of this block until recovery is possible.
    std::string unavailable;
    long double oldest_program_age = 0;
};

struct Migration {
    U block, page, started, content, destination;
    GlobalRequestId request;
    bool programming = false;
    std::vector<DataToken> data;
    std::optional<long double> program_age;
    bool destination_retired = false;
};

// Immutable byte chunks addressed by the tokens EventLab actually transports.
// Token 0 denotes an unfilled request slot. Token 1 is the zero-filled sector.
class PayloadStore {
    using Sector = std::array<unsigned char, host_unit_bytes>;
    std::vector<Sector> sectors_{Sector{}, Sector{}};
    std::map<U, U> ordinals_;
    std::ifstream image_;
public:
    PayloadStore(const char* path, const std::set<U>& pages)
        : image_(path, std::ios::binary | std::ios::ate) {
        require(image_ && image_.tellg() == static_cast<std::streamoff>(pages.size() * page_size),
                "payload image must provide one 4 KiB record per listed page in ascending page order");
        for (const U page : pages) ordinals_.emplace(page, ordinals_.size());
        sectors_.reserve(2 + pages.size() * fragments_per_dlu);
    }

    std::shared_ptr<const std::vector<DataToken>> initial(U page, std::istream* full_block = nullptr) {
        auto data = std::make_shared<std::vector<DataToken>>(fragments_per_dlu, DataToken{1});
        const auto ordinal = ordinals_.find(page);
        if (ordinal == ordinals_.end() && !full_block) return data;
        if (ordinal != ordinals_.end()) image_.seekg(static_cast<std::streamoff>(ordinal->second * page_size));
        for (auto& token : *data) {
            Sector sector{};
            if (full_block)
                require(bool(full_block->read(reinterpret_cast<char*>(sector.data()), sector.size())),
                        "short OCP full-block image");
            if (ordinal != ordinals_.end()) {
                Sector listed{};
                auto& destination = full_block ? listed : sector;
                require(bool(image_.read(reinterpret_cast<char*>(destination.data()), destination.size())), "short payload image");
                require(!full_block || listed == sector, "OCP full-block image disagrees with sparse payload");
            }
            token = DataToken{sectors_.size()};
            sectors_.push_back(sector);
        }
        return data;
    }

    bool valid(DataToken token) const { return token.value && token.value < sectors_.size(); }

    void emit(std::ostream& out, const std::vector<DataToken>& data) const {
        constexpr std::string_view hex = "0123456789abcdef";
        for (const auto token : data) {
            require(valid(token), "unfilled payload sector at read completion");
            for (const auto byte : sectors_[token.value]) out << hex[byte >> 4] << hex[byte & 15];
        }
    }
};

struct ReadPayload {
    U base;
    std::vector<DataToken> sectors;
};

struct Completion {
    Request request;
    U ready;
    std::vector<DataToken> data;
    std::string error;
};

// Read-only SG3 mode uses the same public block-first transform as block
// replay. No spare migration, program, erase or maintenance is accepted.
// Each input row is channel, channel-local 64B address and arrival in 1/3 ps.
static int sg3_read_only(int argc,char** argv) {
    require(argc==4,"usage: rolling_page_server --sg3-read-only TR_US STRICT");
    const U tr=strict_decimal(argv[2],4), strict=strict_decimal(argv[3],1);
    require(tr>=2,"invalid SG3 tR");
    std::stringstream trace;
    std::string line;
    while(std::getline(std::cin,line)) {
        std::istringstream in(line);
        std::string c,u,t,extra;
        require(bool(in>>c>>u>>t) && !(in>>extra),"expected channel local64 ticks");
        auto a=sg3::decode(strict_decimal(c,15),strict_decimal(u,(1ull<<29)-1));
        const U global=(a.first+a.row*sg3::public_stripe)*sg3::channels+a.channel;
        require(global==a.logical(),"SG3 block replay address mismatch");
        trace<<global<<" 0 64 "<<sg3::ps_ceil(strict_decimal(t,UINT64_MAX))<<'\n';
    }
    require(!std::cin.bad(),"unreadable SG3 input");
    std::vector<std::string> args={"rolling_page_server","--profile","sk-hynix-3tb",
        "--anns-dlu","1","--preloaded","1","--timed","1","--tr-ps",std::to_string(tr*1000000),
        "--serial-bank",std::to_string(strict)};
    std::vector<char*> pointers;
    for(auto& arg:args)pointers.push_back(arg.data());
    return detailed_read_service(int(pointers.size()),pointers.data(),trace);
}

int main(int argc, char** argv) try {
    if(argc>1 && std::string_view(argv[1])=="--sg3-read-only")return sg3_read_only(argc,argv);
    const bool ftl = argc >= 9 && std::string_view(argv[2]) == "--ftl";
    require(argc == 2 || argc == 4 || ftl,
            "usage: rolling_page_server image [threshold rewrite-ps | --ftl threshold dies core-links sense-ps program-ps erase-ps [grade] [--host-channels count] [--frames count] [--hbm-stacks 1|2] [--ocp-single-stack] [--ocp-512gib] [--block-mib 1|2|4] [--disturb-headroom] [--ocp-block-replay full-block-image] [--cecc-at logical-page sense-ordinal]... [--read-fault logical-page sense-ordinal retry|uecc attempts] [--read-retry-budget count] [--read-recovery-headroom senses] [--wordline-profile FILE] [--pool blocks-per-die] [--device-spares-per-bank count] [--replay-buffer-pages count] [--program-fault source-page reusable|unusable count] [--retention lifetime-ps reference-mC activation-meV [--retention-lead reference-ps] [--retention-thermal bounded|sampled] [--retention-history FILE | --retention-from-program]] [--thermal-profile FILE [--thermal-io release-mC light-mC severe-mC shutdown-mC light-gap-ps severe-host-timeout-ps]]]");
    const U threshold = ftl ? strict_decimal(argv[3], 1'000'000'000) :
        argc == 4 ? strict_decimal(argv[2], 1'000'000'000) : 0;
    const U rewrite = argc == 4 ? strict_decimal(argv[3], 1'000'000'000'000) : 0;
    require(argc != 4 || (threshold && rewrite), "positive refresh parameters required");
    const auto dies = ftl ? static_cast<unsigned>(strict_decimal(argv[4], 16)) : 1u;
    const auto cores = ftl ? static_cast<unsigned>(strict_decimal(argv[5], 16)) : 1u;
    U grade = 1, pool_size = 0;
    std::optional<U> configured_channels, configured_frames, configured_block_mib, configured_grade, hbm_stacks;
    std::optional<U> device_spares, replay_buffer_pages, fault_program_page, read_fault_page, retry_budget;
    std::optional<U> configured_recovery_headroom;
    U fault_ordinal = 0, read_fault_count = 0;
    bool retry_fault = false;
    struct CeccInjection { U ordinal, senses = 0; };
    std::map<U, CeccInjection> cecc_points;
    ProgramOutcome injected_outcome = ProgramOutcome::Success;
    U fault_count = 0, injected_failures = 0;
    bool disturb_headroom = false;
    U lifetime_ps = 0, reference_mc = 0, activation_mev = 0;
    std::optional<U> retention_lead;
    std::optional<bool> bounded_retention;
    const char* retention_history = nullptr;
    const char* ocp_replay_image = nullptr;
    bool age_from_program = false;
    const char* thermal_file = nullptr;
    const char* wordline_file = nullptr;
    std::optional<HbfPageIoGate> thermal_io;
    bool single_stack = false, full_capacity = false;
    if (ftl) {
        int arg = 9;
        if (arg < argc && !std::string_view(argv[arg]).starts_with("--")) configured_grade = strict_decimal(argv[arg++], 3);
        while (arg < argc) {
            const std::string_view option = argv[arg++];
            if (option == "--host-channels" && !configured_channels && arg < argc) {
                configured_channels = strict_decimal(argv[arg++], 16);
            } else if (option == "--frames" && !configured_frames && arg < argc) {
                configured_frames = strict_decimal(argv[arg++], 256);
            } else if (option == "--hbm-stacks" && !hbm_stacks && arg < argc) {
                hbm_stacks = strict_decimal(argv[arg++], 2);
                require(*hbm_stacks >= 1, "HBM staging stack count must be 1 or 2");
            } else if (option == "--ocp-512gib" && !full_capacity) {
                full_capacity = true;
            } else if (option == "--block-mib" && !configured_block_mib && arg < argc) {
                configured_block_mib = strict_decimal(argv[arg++], 4);
                require(*configured_block_mib == 1 || *configured_block_mib == 2 || *configured_block_mib == 4,
                        "NAND block size must be 1, 2, or 4 MiB");
            } else if (option == "--device-spares-per-bank" && !device_spares && arg < argc) {
                device_spares = strict_decimal(argv[arg++], 1024);
            } else if (option == "--replay-buffer-pages" && !replay_buffer_pages && arg < argc) {
                replay_buffer_pages = strict_decimal(argv[arg++], ocp_exported_pages);
            } else if (option == "--program-fault" && !fault_program_page && argc - arg >= 3) {
                fault_program_page = strict_decimal(argv[arg++], ocp_exported_pages - 1);
                const std::string_view kind = argv[arg++];
                require(kind == "reusable" || kind == "unusable", "invalid injected NAND failure");
                injected_outcome = kind == "reusable" ? ProgramOutcome::FailedReusable : ProgramOutcome::FailedUnusable;
                fault_count = strict_decimal(argv[arg++], 1'000'000);
                require(fault_count, "program fault needs a positive attempt count");
            } else if (option == "--read-fault" && !read_fault_page && argc - arg >= 4) {
                read_fault_page = strict_decimal(argv[arg++], ocp_exported_pages - 1);
                fault_ordinal = strict_decimal(argv[arg++], 1'000'000'000);
                const std::string_view kind = argv[arg++];
                require(kind == "retry" || kind == "uecc", "read fault must be retry or uecc");
                retry_fault = kind == "retry";
                read_fault_count = strict_decimal(argv[arg++], 1'000'000);
                require(fault_ordinal && read_fault_count, "read fault requires positive sense ordinal and count");
            } else if (option == "--read-retry-budget" && !retry_budget && arg < argc) {
                retry_budget = strict_decimal(argv[arg++], 1'000'000);
            } else if (option == "--read-recovery-headroom" && !configured_recovery_headroom && arg < argc) {
                configured_recovery_headroom = strict_decimal(argv[arg++], 1'000'000'000);
            } else if (option == "--ocp-block-replay" && !ocp_replay_image && arg < argc) {
                ocp_replay_image = argv[arg++];
            } else if (option == "--cecc-at" && argc - arg >= 2) {
                const U page = strict_decimal(argv[arg++], ocp_exported_pages - 1);
                const U ordinal = strict_decimal(argv[arg++], 1'000'000'000);
                require(ordinal, "CECC requires a positive page sense ordinal");
                require(cecc_points.emplace(page, CeccInjection{ordinal}).second, "duplicate CECC page");
            } else if (option == "--wordline-profile" && !wordline_file && arg < argc) {
                wordline_file = argv[arg++];
            } else if (option == "--disturb-headroom" && !disturb_headroom) {
                require(threshold, "disturb headroom requires a positive physical sense threshold");
                disturb_headroom = true;
            } else if (option == "--pool" && !pool_size && argc - arg >= 1) {
                pool_size = strict_decimal(argv[arg++], 1024);
                require(pool_size, "pool needs at least one block per die");
            } else if (option == "--retention" && !lifetime_ps && argc - arg >= 3) {
                lifetime_ps = strict_decimal(argv[arg++], 1'000'000'000'000'000'000);
                reference_mc = strict_decimal(argv[arg++], 105'000);
                activation_mev = strict_decimal(argv[arg++], 3'000);
                require(lifetime_ps, "retention requires a positive lifetime");
            } else if (option == "--retention-lead" && !retention_lead && arg < argc) {
                retention_lead = strict_decimal(argv[arg++], 1'000'000'000'000'000'000);
            } else if (option == "--retention-thermal" && !bounded_retention && arg < argc) {
                const std::string_view mode = argv[arg++];
                require(mode == "bounded" || mode == "sampled", "retention thermal mode must be bounded or sampled");
                bounded_retention = mode == "bounded";
            } else if (option == "--retention-history" && !retention_history && !age_from_program && arg < argc) {
                retention_history = argv[arg++];
            } else if (option == "--retention-from-program" && !retention_history && !age_from_program) {
                age_from_program = true;
            } else if (option == "--thermal-profile" && !thermal_file && arg < argc) {
                thermal_file = argv[arg++];
            } else if (option == "--ocp-single-stack" && !single_stack) {
                single_stack = true;
            } else if (option == "--thermal-io" && !thermal_io && argc - arg >= 6) {
                std::array<U, 4> temps{};
                for (auto& temp : temps) temp = strict_decimal(argv[arg++], 150000);
                const auto gap = strict_decimal(argv[arg++], 1'000'000'000'000'000'000);
                const auto timeout = strict_decimal(argv[arg++], 1'000'000'000'000'000'000);
                thermal_io.emplace(temps[0], temps[1], temps[2], temps[3], gap, timeout);
            } else throw std::invalid_argument("invalid FTL option");
        }
    }
    require(!retention_lead || *retention_lead < lifetime_ps,
            "retention lead requires --retention and must be shorter than lifetime");
    require((!retention_history && !age_from_program) || lifetime_ps, "initial retention age requires --retention");
    require(!bounded_retention || (lifetime_ps && thermal_file), "retention thermal mode requires --retention and --thermal-profile");
    require(!thermal_io || thermal_file, "thermal I/O admission requires --thermal-profile");
    require(!configured_recovery_headroom || disturb_headroom, "read recovery headroom requires --disturb-headroom");
    const U recovery_headroom = disturb_headroom ? configured_recovery_headroom.value_or(2 * read_fault_count) : 0;
    require(!disturb_headroom || recovery_headroom >= 2 * read_fault_count,
            "read recovery headroom too small for the configured fault envelope");
    // Ordinary profiles retain the 2 GiB application window. Table 3 instead
    // specifies the exported capacity of the entire device, including its host pool.
    grade = configured_grade.value_or(full_capacity ? 3 : 1);
    require(grade, "speed grade must be 1, 2 or 3");
    const U channels = configured_channels.value_or(full_capacity ? 16 : 2), frames = configured_frames.value_or(8);
    require(dies && (dies & (dies - 1)) == 0, "die count must be a positive power of two");
    require(channels && (channels & (channels - 1)) == 0, "host channel count must be a positive power of two");
    if (full_capacity) {
        require(channels == 16 && dies == 1 && grade >= 2, "512 GiB profile requires 16 channels, one die each and grade 2 or 3");
        require(pool_size, "512 GiB profile requires an explicit host --pool blocks-per-die");
        single_stack = true;
    }
    constexpr U banks = 16;
    const U pages_per_block = configured_block_mib.value_or(1) * (1ULL << 20) / page_size;
    const U pages_per_row = channels * dies * banks * pages_per_block;
    const U capacity_basis = full_capacity ? ocp_exported_pages : default_user_pages;
    require(capacity_basis % pages_per_row == 0, "host address range must contain complete striped block rows");
    const U rows = capacity_basis / pages_per_row;
    const U reserve_rows = pool_size ? (pool_size + banks - 1) / banks : (ftl ? rows : 0);
    require(!full_capacity || reserve_rows < rows, "host reserve leaves no application data");
    const U user_rows = full_capacity ? rows - reserve_rows : rows;
    const U max_pages = user_rows * pages_per_row;
    require(!replay_buffer_pages || *replay_buffer_pages <= capacity_basis, "replay buffer exceeds configured address profile");
    Geometry g{static_cast<unsigned>(channels), dies, banks, static_cast<unsigned>(pages_per_block), user_rows + reserve_rows,
               static_cast<unsigned>(device_spares.value_or(0))};
    std::ifstream image(argv[1]);
    require(bool(image), "cannot open sparse backing list");
    std::string token;
    std::set<U> pages;
    while (image >> token)
        require(pages.insert(strict_decimal(token, max_pages - 1)).second, "duplicate backing page");
    require(image.eof() && !image.bad() && !pages.empty(), "missing sparse backing pages");
    const bool maintenance_enabled = threshold || lifetime_ps || !cecc_points.empty() ||
                                     read_fault_page.has_value() || wordline_file;
    std::optional<HbfWordlineDisturb> wordlines;
    if (wordline_file) wordlines.emplace(HbfWordlineDisturb::read(wordline_file, pages_per_block));
    std::optional<PayloadStore> payload;
    if (const char* path = std::getenv("HBF_PAYLOAD_IMAGE")) {
        require(ftl, "payload image requires --ftl");
        payload.emplace(path, pages);
    }
    require(!ocp_replay_image || payload.has_value(), "OCP full-block replay requires HBF_PAYLOAD_IMAGE");
    std::optional<U> fault_copy_page;
    if (const char* page = std::getenv("HBF_PAYLOAD_FAULT_COPY_PAGE")) {
        fault_copy_page = strict_decimal(page, max_pages - 1);
        require(payload && maintenance_enabled && pages.contains(*fault_copy_page), "invalid copy fault fixture");
    }

    require(!ocp_replay_image || !fault_copy_page, "copy corruption injection requires a NAND-source migration");
    const U max_physical_layers = grade == 1 ? 8 : 16;
    if (single_stack) {
        // OCP 4.3/4.6: disjoint dies per host channel and a two-bit local
        // die field. Table 4 limits the height of the entire package.
        require(dies <= 4, "single stack exceeds two-bit per-channel die selector");
        require(g.host_channels * dies <= max_physical_layers, "single stack exceeds speed grade height");
    }
    StaticDeviceDescription desc(g, {4096, 8, false, true},
        {4096, Tick{100000000}, g.block_group_dlus()}, {cores, {}});
    EventQueue events;
    ExecutionConfiguration cfg;
    cfg.media_timing.sense = Tick{2720000};
    if (ftl) {
        cfg.media_timing.sense = Tick{strict_decimal(argv[6], 1'000'000'000'000)};
        cfg.media_timing.program = Tick{strict_decimal(argv[7], 1'000'000'000'000)};
        cfg.media_timing.erase = Tick{strict_decimal(argv[8], 1'000'000'000'000)};
        require(cfg.media_timing.sense.value && cfg.media_timing.program.value &&
                cfg.media_timing.erase.value, "positive NAND timing parameters required");
        cfg.ucie.speed_grade = static_cast<UcieSpeedGrade>(grade);
    }
    cfg.core_bytes_per_ns = 16;
    cfg.read_dispatch.wait = Tick{0};
    cfg.ucie.accounting = LinkAccounting::PayloadV3;
    bool initializing = true;
    U origin = 0;
    std::ofstream trace_output;
    if (const char* path = std::getenv("HBF_FTL_TRACE")) {
        trace_output.open(path);
        require(bool(trace_output), "cannot open FTL trace");
        cfg.core_observer = [&](ChannelId ch, std::uint32_t core, Tick arrival, Tick start, Tick end) {
            if (initializing) return;
            trace_output << "CORE " << ch << ' ' << core << ' ' << arrival.value - origin
                         << ' ' << start.value - origin << ' ' << end.value - origin << '\n';
        };
    }
    DeviceDriver device(desc, cfg, events);
    RoundRobinInterleaver map(GlobalByteAddress{0}, g.host_channels, g.channel_bytes(), page_size);
    HostConfiguration hc;
    if (replay_buffer_pages) hc.retained_fragments = *replay_buffer_pages * fragments_per_dlu;
    hc.max_logical_fragments = 32'000'000 + max_pages * page_size / host_unit_bytes;
    hc.writes = WriteCommandMode::Burst4096;
    hc.hints = ReadHintMode::AllRegular;
    HostDriver host(device, events, map, hc);
    if (read_fault_page || retry_budget) host.set_read_retry_budget(retry_budget.value_or(4));
    if ((thermal_io || read_fault_page) && trace_output.is_open()) host.set_trace([&](const HostTrace& item) {
        if (initializing) return;
        trace_output << "WIRE " << item.at.value - origin << ' ' << item.action << ' '
                     << item.command.value << ' ' << item.unit.value << ' ' << item.block.channel << ' '
                     << (item.replay ? "replay" : "ordinary") << ' ' << (item.op == Op::Read ? "R" : "W")
                     << ' ' << item.bytes << ' ' << item.pass;
        if (read_fault_page) trace_output << ' ' << static_cast<unsigned>(item.retry_stage);
        trace_output << '\n';
    });
    U next_id = 1;
    std::map<U, BlockState> blocks;
    const U stride = g.host_channels * g.lanes();
    // §5.7 uses channel-local 64-byte units. The model's immutable
    // device description supplies R1..R5 at initialization.
    const auto& device_geometry = desc.geometry();
    const U r3 = device_geometry.pages_per_block, r4 = fragments_per_dlu, r5 = device_geometry.lanes();
    if (ocp_replay_image && trace_output.is_open())
        trace_output << "OCP-REPLAY-GEOMETRY " << device_geometry.dies_per_channel << ' '
                     << device_geometry.banks_per_die << ' ' << r3 << ' ' << r4 << ' ' << r5 << '\n';
    auto block_first = [&](U page) {
        const auto a = map.map(GlobalByteAddress{page * page_size});
        if (ocp_replay_image) {
            const U a1 = a.local.value / host_unit_bytes;
            const U l1 = a1 / r4;
            const U l2 = sg3::block_first_local(l1, r3, r5);
            return l2 * device_geometry.host_channels + a.channel;
        }
        return page - stride * device.layout().logical_view(a).page;
    };
    auto die_of = [&](U page) { return page % g.host_channels * dies + page / (g.host_channels * g.banks_per_die) % dies; };
    for (U page : pages) {
        const U first = block_first(page);
        auto& block = blocks[first];
        block.last = std::max(block.last, page);
        block.physical = first;
    }
    std::ifstream full_block_image;
    // The full image contains each represented bank-block in ascending block-first
    // GLOBAL page order, with every stripe position explicitly supplied, including holes.
    std::map<U, std::shared_ptr<const std::vector<DataToken>>> host_mirror;
    if (ocp_replay_image) {
        full_block_image.open(ocp_replay_image, std::ios::binary | std::ios::ate);
        const U bytes = checked_mul(checked_mul(blocks.size(), pages_per_block), page_size);
        require(full_block_image && full_block_image.tellg() == static_cast<std::streamoff>(bytes),
                "OCP full-block image must contain exactly R3 explicitly supplied DLUs per represented bank-block");
        full_block_image.seekg(0);
        for (auto& [first, block] : blocks) {
            block.last = first + (pages_per_block - 1) * stride;
            for (U page = first; page <= block.last; page += stride) pages.insert(page);
        }
    }
    for (const auto& point : cecc_points) require(pages.contains(point.first), "CECC needs a mapped page");
    require(!read_fault_page || pages.contains(*read_fault_page), "read fault needs a mapped page");
    require(!fault_program_page || (maintenance_enabled && pages.contains(*fault_program_page)),
            "program fault needs a mapped page and active maintenance");
    if (retention_history) {
        std::ifstream history(retention_history);
        require(bool(history), "cannot open retention history");
        std::set<U> seen;
        std::string line;
        while (std::getline(history, line)) {
            std::istringstream row(line);
            std::string key, value, extra;
            if (!(row >> key)) continue;
            require(bool(row >> value) && !(row >> extra), "retention history expects block-first-page reference-age-ps");
            const U first = strict_decimal(key, max_pages - 1);
            require(blocks.contains(first) && seen.insert(first).second, "unknown or duplicate retention history block");
            // Relative to the snapshot boundary until its absolute epoch is known.
            blocks.at(first).oldest_program_age = -static_cast<long double>(strict_decimal(value, std::numeric_limits<U>::max()));
        }
        require(history.eof() && !history.bad(), "cannot read retention history");
    }
    for (auto& [first, block] : blocks) {
        block.demand_limit = threshold;
        if (disturb_headroom) {
            // Copy reads visit every page in the programmed prefix, including
            // zero-filled gaps in a sparse image. Any one can miss the cache.
            const U copy_pages = ocp_replay_image ? 0 : (block.last - first) / stride + 1;
            require(threshold > copy_pages + recovery_headroom, "disturb headroom leaves no demand sense after reserving the programmed prefix and read recovery");
            // Each injected failed fill can require a regular sibling refill
            // plus a fresh sense for the stage-bearing retry. Reserve on every
            // block, without using knowledge of the injected fault's address.
            block.demand_limit -= copy_pages + recovery_headroom;
        }
    }
    std::optional<HbfRefreshPool> pool;
    if (pool_size) {
        pool.emplace(g.host_channels * dies);
        for (const auto& [first, _] : blocks) pool->add_live(first);
        for (U lane = 0; lane < g.host_channels * dies; ++lane) {
            const U ch = lane / dies, die = lane % dies;
            for (U i = 0; i < pool_size; ++i) {
                // The capacity profile allocates from the high end of the exported
                // device. Even a one-slot pool can use the very last physical page.
                const U slot = full_capacity ? reserve_rows * banks - 1 - i : i;
                const U first = max_pages + (slot / banks) * g.pages_per_block * stride +
                                (die * banks + slot % banks) * g.host_channels + ch;
                pool->add_spare(lane, first);
            }
        }
    }
    hbfsim::physical::hbm::HbmConfig mem;
    mem.capacity_bytes = 1 << 20;
    mem.stacks = static_cast<unsigned>(hbm_stacks.value_or(1));
    require(frames && (!ftl || (frames + channels * dies) * page_size <= mem.capacity_bytes),
            "foreground and per-die migration frames must fit in staging HBM");
    mem.refresh_enabled = false;
    const U hbm_capacity = ftl ? (frames + g.host_channels * dies) * page_size / mem.burst_bytes() : 2048;
    struct StagingLane {
        U bursts = 0, reserved_ps = 0, end = 0;
    };
    std::vector<StagingLane> staging_lanes(mem.stacks * mem.channels_per_stack * mem.pseudo_channels_per_channel);
    OnlineHbm hbm(mem, hbm_capacity, [&](U t, std::function<void()> f) {
        events.schedule_at(Tick{t}, EventPhase::Completion, std::move(f));
    }, [&](U lane, U start, U end, U) {
        auto& stats = staging_lanes.at(lane);
        ++stats.bursts;
        stats.reserved_ps += end - start;
        stats.end = end;
    });
    if (lifetime_ps || thermal_file) hbm.enable_quiescent_rebase();
    using SenseAddress = std::tuple<U, U, U, U, U>;
    std::set<SenseAddress> sensed, sensed_ever;
    U senses = 0, repeated = 0, cross_batch = 0;
    auto target_address = [&](U address, U logical, U physical) {
        return physical * page_size + (address - logical * page_size);
    };
    auto request_bank = [&](const Request& r) {
        if (!pool) return (r.address / page_size) % stride;
        return blocks.at(block_first(r.address / page_size)).physical % stride;
    };
    std::vector<std::map<U, U>> due(g.host_channels * dies); // logical block -> first eligibility time
    std::optional<HbfRetentionCalendar> retention;
    if (lifetime_ps) retention.emplace(due.size(), lifetime_ps, reference_mc, activation_mev,
                                        retention_lead.value_or(0));
    std::optional<HbfThermalFeedback> thermal;
    if (thermal_file) {
        auto profile = HbfThermalProfile::read(thermal_file, due.size());
        require(profile.layers <= max_physical_layers, "thermal geometry exceeds speed grade stack limit");
        if (single_stack) {
            const std::set<U> assigned(profile.lane_layers.begin(), profile.lane_layers.end());
            require(assigned.size() == profile.lane_layers.size(),
                    "single stack requires distinct physical heights for independent dies");
        }
        thermal.emplace(std::move(profile));
    }
    U retention_notices = 0, retention_refreshes = 0, disturb_refreshes = 0, both_refreshes = 0;
    U late_commits = 0;
    long double worst_overrun_ps = 0;
    std::vector<bool> writing(due.size());
    std::vector<std::optional<Migration>> migrations(due.size());
    std::map<U, U> maintenance_requests;
    std::set<U> sense_reservations;
    std::map<U, U> wear;
    // A device replacement is invisible in the host's relocation pool. Only
    // hidden silicon blocks need a reverse lookup for foreground sense accounting.
    std::map<U, U> host_slot_for_hidden;
    auto block_base = [&](const auto& p) {
        return ((p.block * g.pages_per_block * g.lanes() + p.die * g.banks_per_die + p.bank)
                 * g.host_channels + p.channel);
    };
    auto media_block = [&](U slot) {
        return block_base(device.physical_address(map.map(GlobalByteAddress{slot * page_size})));
    };
    std::map<U, U> physical_epoch_senses;
    U fault_page_senses = 0, read_errors = 0, retry_delivered = 0, retried = 0, uecc_delivered = 0;
    U aborted_copies = 0, supplemental_senses = 0;
    std::optional<U> failed_sector;
    std::uint8_t expected_stage = 0;
    if (read_fault_page) {
        const U first = block_first(*read_fault_page), offset = (*read_fault_page - first) / stride;
        device.set_read_fault([&, first, offset](const ReadOperation& op) -> ReadFault {
            const U physical = block_base(op.physical);
            if (initializing || op.physical.page != offset || physical != media_block(blocks.at(first).physical))
                return {};
            ++fault_page_senses;
            if (read_errors == read_fault_count || fault_page_senses < fault_ordinal) return {};
            // Subsequent retry stages apply only to the failed 64-byte address.
            // Other fragments can populate the page cache while the host reacts.
            if (retry_fault && failed_sector &&
                (*failed_sector != op.physical.byte_offset || op.retry_stage != expected_stage)) return {};
            failed_sector = op.physical.byte_offset;
            ++read_errors;
            const auto status = retry_fault ? ReadStatus::RetryRequired : ReadStatus::UncorrectableRefresh;
            const auto detail = static_cast<std::uint8_t>(retry_fault ? (op.retry_stage + 2) % 7 + 1 :
                (threshold && physical_epoch_senses.at(physical) > threshold ? 1 : 2));
            expected_stage = detail;
            if (trace_output.is_open())
                trace_output << "READ-FAULT " << *read_fault_page << ' ' << physical << ' ' << op.physical.byte_offset
                             << ' ' << static_cast<unsigned>(op.retry_stage) << ' ' << static_cast<unsigned>(status)
                             << ' ' << static_cast<unsigned>(detail) << ' ' << events.now().value - origin << '\n';
            return {status, detail};
        });
    }
    U cecc_generated = 0, cecc_received = 0, cecc_refreshes = 0;
    auto cecc_point_for = [&](const PhysicalNandAddress& p) {
        const U physical = block_base(p);
        const auto hidden = host_slot_for_hidden.find(physical);
        const U slot = hidden == host_slot_for_hidden.end() ? physical : hidden->second;
        const auto& job = migrations[p.channel * dies + p.die];
        const U first = job ? job->block : pool ? pool->owner(slot) : slot % max_pages;
        return cecc_points.find(first + stride * p.page);
    };
    if (!cecc_points.empty()) {
        device.set_corrected_read([&](const ReadOperation& read) {
            if (initializing) return CorrectedReadReason::None;
            const auto point = cecc_point_for(read.physical);
            if (point == cecc_points.end() || point->second.senses != point->second.ordinal)
                return CorrectedReadReason::None;
            const U physical = block_base(read.physical);
            ++cecc_generated;
            const U count = physical_epoch_senses.at(physical);
            const auto reason = threshold && count > threshold ? CorrectedReadReason::ExcessReads
                                                               : CorrectedReadReason::BlockHealth;
            if (trace_output.is_open())
                trace_output << "CECC-SENSE " << point->first << ' ' << physical << ' ' << count << ' '
                             << static_cast<unsigned>(reason) << ' ' << events.now().value - origin << '\n';
            return reason;
        });
    }
    U physical_senses = 0, max_epoch_senses = 0, epochs_at_trigger = 0, epochs_over_trigger = 0, senses_over_trigger = 0;
    U wl_observations = 0, wl_foreground = 0, wl_copy = 0, wl_commits = 0, wl_peak = 0;
    U refreshes = 0, write_time = 0, copy_reads = 0, copy_programs = 0, copy_erases = 0, copy_senses = 0;
    device.set_trace([&](const DeviceTrace& trace) {
        if (!trace.target) return;
        const auto& p = *trace.target;
        const U physical = block_base(p);
        const std::string_view action = trace.action;
        if (ftl && action == "erase-finish") {
            wear[physical] = device.media().erase_count(block_of(p));
            physical_epoch_senses.erase(physical);
            if (wordlines) wordlines->erase(physical);
        }
        if (initializing) {
            if (age_from_program && trace_output.is_open() && p.page == 0 && action == "program-finish")
                trace_output << "IMAGE-PROGRAM " << physical << ' ' << trace.at.value << '\n';
            return;
        }
        // Count every issued physical sense, including refresh copy reads. A
        // physical erase starts a new epoch on this block regardless of its
        // current logical owner. Cache hits do not issue a sense.
        if (ftl && action == "sense-issue") {
            const auto count = ++physical_epoch_senses[physical];
            if (!cecc_points.empty()) {
                const auto point = cecc_point_for(p);
                if (point != cecc_points.end()) ++point->second.senses;
            }
            require(!disturb_headroom || count <= threshold, "physical disturb headroom exhausted");
            ++physical_senses;
            max_epoch_senses = std::max(max_epoch_senses, count);
            if (threshold) {
                epochs_at_trigger += count == threshold;
                epochs_over_trigger += count == threshold + 1;
                senses_over_trigger += count > threshold;
            }
        }
        if (trace_output.is_open())
            trace_output << "NAND " << trace.action << ' ' << trace.at.value - origin << ' '
                         << trace.identity << ' ' << p.channel << ' ' << p.die << ' ' << p.bank
                         << ' ' << p.block << ' ' << p.page << '\n';
        const U lane = p.channel * dies + p.die;
        if (thermal && thermal->nand(action, lane, trace.at.value - origin) && retention && bounded_retention.value_or(true)) {
            // The calendar first accrues the OLD rate through the pulse time.
            // The new envelope is valid from the pulse until the next sensor
            // sample or energetic NAND event, whichever occurs first.
            thermal->apply_temperature(*retention, trace.at.value, true);
        }
        if (wordlines && action == "sense-issue") {
            const auto& job = migrations[lane];
            const auto hidden = host_slot_for_hidden.find(physical);
            const U slot = hidden == host_slot_for_hidden.end() ? physical : hidden->second;
            const U first = job ? job->block : pool ? pool->owner(slot) : slot % max_pages;
            auto& block = blocks.at(first);
            require(physical == media_block(block.physical), "wordline sense outside authoritative source");
            const auto exposure = wordlines->observe(physical, p.page, (block.last-first)/stride + 1);
            ++wl_observations;
            wl_peak = std::max(wl_peak, exposure.peak);
            if (exposure.crossed) {
                if (job) ++wl_copy;
                else {
                    ++wl_foreground;
                    block.wordline_due = true;
                    due[lane].try_emplace(first, events.now().value);
                }
                if (trace_output.is_open())
                    trace_output << "WL-CROSS " << first << ' ' << physical << ' ' << p.page << ' '
                                 << exposure.victim->domain << ' ' << exposure.victim->wordline << ' '
                                 << exposure.peak << ' ' << (job ? "copy" : "foreground") << ' '
                                 << trace.at.value - origin << '\n';
            }
        }
        if (migrations[lane]) {
            if (action == "sense-issue") ++copy_senses;
            if (action == "erase-finish") ++copy_erases;
            return;
        }
        if (action != "sense-issue") return;
        if (threshold) {
            const auto hidden = host_slot_for_hidden.find(physical);
            const U slot = hidden == host_slot_for_hidden.end() ? physical : hidden->second;
            const U first = pool ? pool->owner(slot) : slot % max_pages;
            auto& block = blocks.at(first);
            const U page = first + stride * p.page;
            if (ftl && !sense_reservations.erase(page)) {
                require(read_fault_page == page && read_errors, "sense without reservation");
                ++supplemental_senses;
                if (!disturb_headroom) ++block.supplementary_reads;
                if (trace_output.is_open())
                    trace_output << "SUPPLEMENTAL-SENSE " << page << ' ' << physical << ' ' << trace.at.value - origin << '\n';
            } else {
                require(!writing[lane] && block.reads < block.demand_limit, "disturb policy violation");
                if (ftl) {
                    require(block.reserved, "empty demand reservation");
                    --block.reserved;
                }
                ++block.reads;
            }
            if (block.reads + block.supplementary_reads >= block.demand_limit) {
                block.disturb_due = true;
                due[lane].try_emplace(first, events.now().value);
            }
        }
        ++senses;
        const SenseAddress key{p.channel, p.die, p.bank, p.block, p.page};
        if (!sensed.insert(key).second) ++repeated;
        else if (!sensed_ever.insert(key).second) ++cross_batch;
    });
    // The completion trace includes both successes and failed programs. Only
    // a successful first page can establish a destination's retention age.
    device.set_program_outcome([&](const ProgramOperation& op) {
        const U lane = op.physical.channel * dies + op.physical.die;
        if (initializing) {
            if (age_from_program && op.physical.page == 0)
                blocks.at(block_base(op.logical)).oldest_program_age = retention->age(lane, events.now().value);
            return ProgramOutcome::Success;
        }
        auto& job = migrations.at(lane).value();
        require(job.programming && job.destination == block_base(op.logical), "unexpected migration program target");
        const U source_page = job.block + stride * op.physical.page;
        if (ocp_replay_image) {
            const auto local = map.map(GlobalByteAddress{source_page * page_size});
            require(op.dlu.channel == local.channel && op.dlu.dlu.value == local.local.value / page_size,
                    "OCP program did not target its channel-local source DLU");
            if (trace_output.is_open())
                trace_output << "OCP-PROGRAM " << job.block << ' ' << op.dlu.channel << ' ' << op.dlu.dlu.value
                             << ' ' << op.physical.page << ' ' << events.now().value - origin << '\n';
        }
        if (fault_program_page == source_page && injected_failures < fault_count) {
            ++injected_failures;
            if (trace_output.is_open())
                trace_output << "PROGRAM-FAIL " << source_page << ' ' << block_base(op.physical)
                             << ' ' << events.now().value - origin << '\n';
            return injected_outcome;
        }
        if (retention && op.physical.page == 0) job.program_age = retention->age(lane, events.now().value);
        return ProgramOutcome::Success;
    });
    std::deque<Request> queue;
    std::vector<std::optional<Request>> slots(frames);
    std::map<U, U> pending;
    std::map<U, std::string> terminal_reads;
    if (read_fault_page) host.set_read_error_handler([&](GlobalRequestId id, GlobalByteAddress address,
            const ReadResponse& response, std::uint8_t sent_stage, bool will_retry) {
        const bool uecc = response.status == ReadStatus::UncorrectableRefresh;
        uecc_delivered += uecc;
        retry_delivered += !uecc;
        retried += will_retry;
        if (!will_retry)
            terminal_reads.try_emplace(id.value, uecc ? "UncorrectableRead" : "ReadRetryBudgetExhausted");
        if (trace_output.is_open())
            trace_output << "READ-ERROR-HOST " << id.value << ' ' << address.value << ' '
                         << static_cast<unsigned>(sent_stage) << ' ' << static_cast<unsigned>(response.status) << ' '
                         << static_cast<unsigned>(response.user_info) << ' ' << will_retry << ' '
                         << events.now().value - origin << '\n';
    });
    if (!cecc_points.empty()) host.set_corrected_read_handler([&](GlobalRequestId id, const ReadResponse& response) {
        const auto copy = maintenance_requests.find(id.value);
        const U first = copy == maintenance_requests.end()
            ? block_first(slots.at(pending.at(id.value))->address / page_size)
            : migrations.at(copy->second)->block;
        auto& block = blocks.at(first);
        block.health_due = true;
        due[die_of(first)].try_emplace(first, events.now().value);
        ++cecc_received;
        if (trace_output.is_open())
            trace_output << "CECC-HOST " << id.value << ' ' << first << ' '
                         << static_cast<unsigned>(response.status) << ' '
                         << static_cast<unsigned>(response.corrected_reason) << ' '
                         << events.now().value - origin << '\n';
    });
    std::map<U, ReadPayload> payload_reads;
    if (payload) host.set_read_sector_handler([&](GlobalRequestId id, GlobalByteAddress address, DataToken token) {
        auto& read = payload_reads.at(id.value);
        require(address.value >= read.base && (address.value - read.base) % host_unit_bytes == 0 &&
                payload->valid(token), "invalid received payload sector");
        auto& position = read.sectors.at((address.value - read.base) / host_unit_bytes);
        require(!position.value, "duplicate received payload sector");
        position = token;
    });
    auto take_payload = [&](GlobalRequestId id) {
        if (!payload) return std::vector<DataToken>{};
        auto read = payload_reads.extract(id.value);
        require(!read.empty(), "missing payload request");
        auto& data = read.mapped().sectors;
        require(std::all_of(data.begin(), data.end(), [&](DataToken t) { return payload->valid(t); }),
                "missing received payload sector");
        return std::move(data);
    };
    std::vector<Completion> completions;
    std::deque<Completion> offered_completions;
    std::map<U, U> offered_groups;
    auto deliver = [&](const Request& request, U ready, std::vector<DataToken> data, std::string error = {}) {
        Completion result{request, ready - origin, std::move(data), std::move(error)};
        if (request.group) offered_completions.push_back(std::move(result));
        else completions.push_back(std::move(result));
    };
    unsigned busy = 0, peak = 0;
    std::string policy;
    auto send_io = [&](GlobalRequest& work, std::optional<U> foreground, U wait) {
        const U now = events.now().value;
        work.not_before = Tick{checked_add(now, 1)};
        if (trace_output.is_open()) {
            if (foreground)
                trace_output << "FG-ISSUE " << work.id.value << ' ' << *foreground << ' ' << work.bytes
                             << ' ' << now - origin << '\n';
            if (thermal_io)
                trace_output << "IO-ADMIT " << now - origin << ' ' << (foreground ? "FG" : "COPY")
                             << ' ' << work.id.value << ' ' << work.bytes << ' '
                             << HbfPageIoGate::name(thermal_io->sensor.mode()) << ' ' << wait << '\n';
        }
        host.submit(work);
    };
    auto submit_io = [&](GlobalRequest work, std::optional<U> foreground) {
        if (!thermal_io) { send_io(work, foreground, 0); return; }
        const U now = events.now().value;
        thermal_io->push(std::move(work), foreground, now);
        thermal_io->service(now, send_io);
    };
    auto observe_sensor = [&] {
        if (!thermal_io) return;
        double peak_mc = thermal->sampled_mc(0);
        for (U i = 1; i < thermal->layers(); ++i) peak_mc = std::max(peak_mc, thermal->sampled_mc(i));
        const auto before = thermal_io->sensor.mode(), after = thermal_io->sensor.observe(peak_mc);
        if (before != after && trace_output.is_open())
            trace_output << "THERM-MODE " << events.now().value - origin << ' ' << HbfPageIoGate::name(before)
                         << ' ' << HbfPageIoGate::name(after) << ' ' << peak_mc << '\n';
        host.pause_handoffs(after == HbfThermalAdmission::Mode::Severe || after == HbfThermalAdmission::Mode::Shutdown);
        if (after == HbfThermalAdmission::Mode::Shutdown && (!pending.empty() || !maintenance_requests.empty()))
            throw std::runtime_error("thermal shutdown: HBF link lost with outstanding I/O");
        thermal_io->service(events.now().value, send_io);
    };
    auto submit_copy = [&](U lane) {
        auto& job = migrations[lane].value();
        const auto& block = blocks.at(job.block);
        const U physical = job.programming ? job.destination : block.physical;
        const auto id = GlobalRequestId{next_id++};
        job.request = id;
        maintenance_requests.emplace(id.value, lane);
        GlobalRequest work{id, job.programming ? Op::Write : Op::Read,
                           GlobalByteAddress{target_address(job.page * page_size, job.block, physical)},
                           page_size};
        if (job.programming) {
            work.content = job.content;
            if (ocp_replay_image) {
                work.write_payload = host_mirror.at(job.page);
                if (trace_output.is_open()) {
                    const auto a = map.map(work.address);
                    trace_output << "OCP-REPLAY-WRITE " << job.block << ' ' << a.channel << ' '
                                 << a.local.value / page_size << ' ' << work.bytes << ' ' << events.now().value - origin << '\n';
                }
            } else if (payload) {
                require(job.data.size() == fragments_per_dlu, "missing staged copy page");
                work.write_payload = std::make_shared<const std::vector<DataToken>>(std::move(job.data));
            }
        } else if (payload) {
            payload_reads.emplace(id.value, ReadPayload{work.address.value,
                                                        std::vector<DataToken>(fragments_per_dlu)});
        } else work.expected_content = block.content;
        submit_io(std::move(work), std::nullopt);
    };
    auto start_copy_page = [&](U lane) {
        if (!ocp_replay_image) { submit_copy(lane); return; }
        migrations[lane]->programming = true;
        // The immutable host image owns the replay payload. Model the 4 KiB
        // host staging read, then send a normal EventLab burst write to that DLU.
        const U stage = (frames + lane) * page_size;
        require(hbm.submit(events.now().value, false, stage, page_size, [&, lane](U, U) { submit_copy(lane); }),
                "OCP host mirror staging read blocked");
    };
    // When an entire die repeatedly renews its blocks while a query waits,
    // offer one valid demand at each subsequent publication. Ordinary patrol
    // sweeps retain maintenance priority.
    struct PatrolService {
        std::optional<U> first_commit;
        bool recurring = false, offer = false;
    };
    std::vector<PatrolService> patrol_service(due.size());
    std::set<U> retired_destinations;
    bool failed_ocp_replay = false;
    auto dedicated_spare = [&](U first) {
        return first + ((blocks.at(first).generation + 1) % 2) * max_pages;
    };
    auto can_read = [&](const Request& r) {
        // Each accepted page may consume one disturb reservation. Requests from
        // different clients can name the same page. Serialize just those duplicates
        // until the first frame releases its reservation and slot.
        if (r.group && threshold && std::any_of(slots.begin(), slots.end(), [&](const auto& slot) {
            return slot && slot->address / page_size == r.address / page_size;
        })) return false;
        if (!maintenance_enabled) return true;
        const U d = die_of(r.address / page_size);
        const U first = block_first(r.address / page_size);
        const auto& block = blocks.at(first);
        const bool turn = patrol_service[d].offer && !due[d].contains(first);
        return !writing[d] && (due[d].empty() || turn) &&
               (!threshold || block.reads + block.reserved + block.supplementary_reads < block.demand_limit);
    };
    std::function<void()> pump = [&] {
        // Retirement is local to the exported slot reported by the device.
        // A valid source still serves until it requires maintenance. At that
        // point fail it explicitly if its die has no usable destination.
        for (U d = 0; !ocp_replay_image && !retired_destinations.empty() && d < due.size(); ++d) {
            if (writing[d]) continue;
            for (auto it = due[d].begin(); it != due[d].end();) {
                const U first = it->first;
                const bool available = pool ? pool->has_spare(d) : !retired_destinations.contains(dedicated_spare(first));
                if (available) { ++it; continue; }
                blocks.at(first).unavailable = "RefreshSpareExhausted";
                if (retention) retention->cancel(d, first);
                it = due[d].erase(it);
            }
        }
        for (auto it = queue.begin(); (read_fault_page || failed_ocp_replay || !retired_destinations.empty()) && it != queue.end();) {
            const auto& error = blocks.at(block_first(it->address / page_size)).unavailable;
            if (error.empty()) { ++it; continue; }
            deliver(*it, events.now().value, {}, error);
            it = queue.erase(it);
        }
        for (U d = 0; maintenance_enabled && d < due.size(); ++d) {
            if (due[d].empty() || writing[d]) continue;
            bool draining = std::any_of(slots.begin(), slots.end(), [&](const auto& slot) {
                return slot && die_of(slot->address / page_size) == d;
            });
            if (draining) continue;
            if (patrol_service[d].offer && std::any_of(queue.begin(), queue.end(), [&](const auto& r) {
                return die_of(r.address / page_size) == d && can_read(r);
            })) continue;
            patrol_service[d].offer = false;
            writing[d] = true;
            auto selected = due[d].begin();
            if (retention) selected = std::min_element(selected, due[d].end(), [](const auto& a, const auto& b) {
                return std::tie(a.second, a.first) < std::tie(b.second, b.first);
            });
            const U target = selected->first;
            if (ftl) {
                const auto& block = blocks.at(target);
                const U destination = ocp_replay_image ? target : pool ? pool->reserve(d) : dedicated_spare(target);
                require(die_of(destination) == d && (ocp_replay_image ? destination == block.physical
                                                                      : destination != block.physical),
                        "invalid refresh destination");
                if (retention) retention->cancel(d, target);
                migrations[d] = Migration{target, target, events.now().value, next_id + 1, destination, {}};
                if (trace_output.is_open()) {
                    trace_output << "START " << target << ' ' << block.generation << ' '
                                 << events.now().value - origin << '\n';
                    if (pool && !ocp_replay_image) trace_output << "RESERVE " << target << ' ' << block.physical << ' '
                                           << destination << ' ' << events.now().value - origin << '\n';
                }
                start_copy_page(d);
                continue;
            }
            events.schedule_at(Tick{events.now().value + rewrite}, EventPhase::Completion,
                               [&, d, target] {
                blocks.at(target).reads = 0;
                due[d].erase(target);
                writing[d] = false;
                ++refreshes;
                write_time += rewrite;
                pump();
            });
        }
        if (policy == "wave" && busy) return;
        for (U frame = 0; frame < frames && !queue.empty(); ++frame) {
            if (slots[frame]) continue;
            auto selected = std::find_if(queue.begin(), queue.end(), can_read);
            if (selected == queue.end()) break;
            if (policy == "bank") {
                auto available = [&](const Request& r) {
                    return can_read(r) && std::none_of(slots.begin(), slots.end(), [&](const auto& in_flight) {
                        return in_flight && request_bank(*in_flight) == request_bank(r);
                    });
                };
                auto limit = selected + std::min<std::ptrdiff_t>(64, queue.end() - selected);
                auto eligible = std::find_if(selected, limit, available);
                if (eligible != limit) selected = eligible;
            }
            const Request r = *selected;
            queue.erase(selected);
            slots[frame] = r;
            const U lane = die_of(r.address / page_size);
            if (patrol_service[lane].offer) {
                patrol_service[lane].offer = false;
                if (trace_output.is_open()) trace_output << "PATROL-TURN " << lane << ' '
                    << r.address / page_size << ' ' << events.now().value - origin << '\n';
            }
            const U first = block_first(r.address / page_size);
            auto& block = blocks.at(first);
            if (threshold) {
                if (ftl) require(sense_reservations.insert(r.address / page_size).second, "duplicate sense reservation");
                ++block.reserved;
            }
            peak = std::max(peak, ++busy);
            const U id = next_id++;
            pending.emplace(id, frame);
            if (r.group && trace_output.is_open())
                trace_output << "FG-GROUP " << id << ' ' << *r.group << ' ' << r.address << '\n';
            GlobalRequest read{GlobalRequestId{id}, Op::Read,
                               GlobalByteAddress{target_address(r.address, first, block.physical)}, r.size};
            if (payload) {
                payload_reads.emplace(id, ReadPayload{read.address.value,
                                                     std::vector<DataToken>(r.size / host_unit_bytes)});
            } else read.expected_content = block.content;
            submit_io(std::move(read), r.address);
        }
    };
    host.set_capacity_retirement_handler([&](LogicalBlockKey address, const WriteResponse& response) {
        // Table 13 also defines bank, die and channel failures. This model's
        // hidden-spare exhaustion emits BUSER[8:6]=1, one exported NAND block.
        require(response.additional_info == 1, "unsupported capacity retirement granularity");
        const U lane = address.channel * dies + address.die;
        const U slot = block_base(address);
        auto& job = migrations.at(lane);
        require(job && job->programming && job->destination == slot, "retirement for unexpected write");
        job->destination_retired = true;
        if (trace_output.is_open())
            trace_output << "RETIRE-REPORT " << slot << ' ' << response.command.value << ' '
                         << static_cast<unsigned>(response.status) << ' ' << static_cast<unsigned>(response.additional_info)
                         << ' ' << events.now().value - origin << '\n';
    });
    host.set_completion_handler([&](const GlobalCompletion& c) {
        const auto failure = terminal_reads.find(c.result.id.value);
        if (auto copy = maintenance_requests.find(c.result.id.value);
                copy != maintenance_requests.end() && migrations[copy->second]->destination_retired) {
            require(c.result.state != LogicalResult::Success, "retired program marked successful");
            const U lane = copy->second;
            const auto& job = migrations.at(lane).value();
            require(job.programming && job.request == c.result.id &&
                    retired_destinations.insert(job.destination).second, "unexpected capacity retirement");
            auto& block = blocks.at(job.block);
            if (ocp_replay_image) {
                // 0x8/1 retires this exported address itself. A retained image
                // supplies bytes, not permission to write the retired address.
                block.unavailable = "RetiredExportedBlock";
                due[lane].erase(job.block);
                if (pool) pool->retire_live(job.block);
            } else if (pool) {
                pool->retire_destination(lane, job.destination);
            }
            const U copy_pages = (block.last - job.block) / stride + 1;
            if (!ocp_replay_image && disturb_headroom && physical_epoch_senses[media_block(block.physical)] +
                    copy_pages + recovery_headroom > threshold) {
                block.unavailable = "RefreshReadLimit";
                due[lane].erase(job.block);
            }
            if (trace_output.is_open())
                trace_output << "RETIRE-SLOT " << job.block << ' ' << job.page << ' ' << job.destination
                             << ' ' << events.now().value - origin << '\n';
            write_time += events.now().value - job.started;
            maintenance_requests.erase(copy);
            migrations[lane].reset();
            writing[lane] = false;
            pump();
            return;
        }
        if (ocp_replay_image && c.result.state != LogicalResult::Success &&
            (c.result.reason == "MissingRecoveryData" || c.result.reason == "RecoveryBudgetExhausted")) {
            const auto copy = maintenance_requests.find(c.result.id.value);
            require(copy != maintenance_requests.end(), "OCP recovery failure outside refresh write");
            const U lane = copy->second;
            const auto& job = migrations[lane].value();
            // The old data may already have been erased. Suppress further die
            // traffic to this logical block until explicit external recovery.
            blocks.at(job.block).unavailable = c.result.reason;
            if (trace_output.is_open())
                trace_output << "OCP-REPLAY-ABORT " << job.block << ' ' << job.page << ' '
                             << c.result.reason << ' ' << events.now().value - origin << '\n';
            failed_ocp_replay = true;
            due[lane].erase(job.block);
            write_time += events.now().value - job.started;
            maintenance_requests.erase(copy);
            migrations[lane].reset();
            writing[lane] = false;
            pump();
            return;
        }
        if (c.result.state != LogicalResult::Success && failure == terminal_reads.end())
            throw std::runtime_error("HBF request failed: " + c.result.reason);
        if (initializing) return;
        if (failure != terminal_reads.end()) {
            require(c.result.state != LogicalResult::Success, "failed read marked successful");
            const auto copy = maintenance_requests.find(c.result.id.value);
            payload_reads.erase(c.result.id.value);
            if (copy != maintenance_requests.end()) {
                const U lane = copy->second;
                const auto& job = migrations.at(lane).value();
                require(!job.programming && job.request == c.result.id, "failure not on active copy read");
                auto& block = blocks.at(job.block);
                block.unavailable = failure->second;
                if (pool) {
                    const auto old = wear.find(media_block(job.destination));
                    pool->abandon(lane, job.destination, old == wear.end() ? 0 : old->second);
                }
                if (trace_output.is_open())
                    trace_output << "COPY-ABORT " << job.block << ' ' << job.page << ' ' << job.destination << ' '
                                 << block.generation << ' ' << failure->second << ' ' << events.now().value - origin << '\n';
                ++aborted_copies;
                due[lane].erase(job.block);
                maintenance_requests.erase(copy);
                migrations[lane].reset();
                writing[lane] = false;
            } else {
                const U frame = pending.at(c.result.id.value);
                const auto& r = slots[frame].value();
                const U page = r.address / page_size, first = block_first(page);
                auto& block = blocks.at(first);
                if (threshold && sense_reservations.erase(page)) --block.reserved;
                // A failed foreground UECC reports no page. Attempt a separate
                // block refresh from the real source; a failed copy cannot publish.
                if (failure->second == "UncorrectableRead") {
                    due[die_of(first)].try_emplace(first, events.now().value);
                }
                deliver(r, events.now().value, {}, failure->second);
                pending.erase(c.result.id.value);
                slots[frame].reset();
                --busy;
            }
            terminal_reads.erase(failure);
            pump();
            return;
        }
        if (auto it = maintenance_requests.find(c.result.id.value); it != maintenance_requests.end()) {
            const U lane = it->second;
            maintenance_requests.erase(it);
            auto& job = migrations[lane].value();
            require(job.request == c.result.id, "migration completion identity mismatch");
            auto& block = blocks.at(job.block);
            if (!job.programming) {
                ++copy_reads;
                job.data = take_payload(c.result.id);
                job.programming = true;
                // One separate host staging page per die, sharing the same HBM queues.
                const U stage = (frames + lane) * page_size;
                require(hbm.submit(events.now().value, true, stage, page_size, [&, lane, stage](U, U end) {
                    require(hbm.submit(end, false, stage, page_size, [&, lane](U, U) {
                        auto& staged = migrations[lane].value();
                        if (fault_copy_page && staged.page == *fault_copy_page) {
                            staged.data.front() = DataToken{1};
                            fault_copy_page.reset();
                        }
                        submit_copy(lane);
                    }),
                            "maintenance HBM source blocked");
                }), "maintenance HBM landing blocked");
                return;
            } else {
                ++copy_programs;
                if (job.page == block.last) {
                    require(!block.reserved && due[lane].contains(job.block), "invalid migration commit");
                    if (retention) {
                        require(job.program_age.has_value(), "missing age of first copied page");
                        require(!retention->due_at(*job.program_age, lane, events.now().value),
                                "destination retention expired during migration");
                        // Until publication, the retiring source is the authoritative mapping.
                        const auto overrun = retention->overrun_ps(block.oldest_program_age, lane, events.now().value);
                        late_commits += overrun > 0;
                        worst_overrun_ps = std::max(worst_overrun_ps, overrun);
                        block.oldest_program_age = *job.program_age;
                        retention->arm(lane, job.block, *job.program_age);
                    }
                    if (pool && !ocp_replay_image)
                        pool->publish(lane, job.block, block.physical, job.destination, wear.at(media_block(block.physical)));
                    const U destination_media = media_block(job.destination);
                    if (destination_media != job.destination) host_slot_for_hidden[destination_media] = job.destination;
                    block.physical = job.destination;
                    ++block.generation;
                    block.content = job.content;
                    block.reads = 0;
                    block.supplementary_reads = 0;
                    retention_refreshes += block.retention_due;
                    disturb_refreshes += block.disturb_due;
                    both_refreshes += block.retention_due && block.disturb_due;
                    cecc_refreshes += block.health_due;
                    wl_commits += block.wordline_due;
                    block.retention_due = block.disturb_due = block.health_due = block.wordline_due = false;
                    due[lane].erase(job.block);
                    if (retention) {
                        auto& service = patrol_service[lane];
                        if (due[lane].empty() || std::none_of(queue.begin(), queue.end(), [&](const auto& r) {
                            return die_of(r.address / page_size) == lane;
                        })) service = {};
                        else {
                            if (service.first_commit == job.block) service.recurring = true;
                            if (!service.first_commit) service.first_commit = job.block;
                            service.offer = service.recurring;
                        }
                    }
                    ++refreshes;
                    write_time += events.now().value - job.started;
                    if (trace_output.is_open()) trace_output << "COMMIT " << job.block << ' '
                        << block.generation << ' ' << events.now().value - origin << '\n';
                    migrations[lane].reset();
                    writing[lane] = false;
                    pump();
                    return;
                }
                job.page += stride;
                job.programming = false;
            }
            start_copy_page(lane);
            return;
        }
        const U frame = pending.at(c.result.id.value);
        pending.erase(c.result.id.value);
        const Request r = slots[frame].value();
        if (trace_output.is_open())
            trace_output << "FG-COMPLETE " << c.result.id.value << ' ' << r.address << ' ' << r.size << ' '
                         << events.now().value - origin << '\n';
        const U landing = frame * page_size + r.address % page_size;
        auto data = take_payload(c.result.id);
        require(hbm.submit(events.now().value, true, landing, r.size,
                           [&, frame, r, landing, data = std::move(data)](U, U end) mutable {
            require(hbm.submit(end, false, landing, r.size,
                               [&, frame, r, data = std::move(data)](U, U ready) mutable {
                deliver(r, ready, std::move(data));
                if (threshold && (!ftl || sense_reservations.erase(r.address / page_size)))
                    --blocks.at(block_first(r.address / page_size)).reserved;
                slots[frame].reset();
                --busy;
                pump();
            }), "HBM drain blocked");
        }), "HBM fill blocked");
    });

    auto collect_patrol = [&] {
        bool added = false;
        if (retention) retention->expire(events.now().value, [&](U lane, U block) {
            blocks.at(block).retention_due = true;
            due[lane].try_emplace(block, events.now().value);
            ++retention_notices;
            added = true;
            if (trace_output.is_open()) trace_output << "RET-DUE " << block << ' ' << lane << ' '
                                                      << events.now().value - origin << '\n';
        });
        return added;
    };
    auto step_clock = [&](std::optional<U> limit, bool follow_patrol = true) {
        const auto device_event = events.next_time();
        const auto patrol = follow_patrol && retention ? retention->next(events.now().value) : std::nullopt;
        const auto held = thermal_io ? host.oldest_held_handoff() : std::nullopt;
        const auto wire_deadline = held ? std::optional<U>{checked_add(held->value, thermal_io->timeout_ps())} : std::nullopt;
        auto gate_event = thermal_io ? thermal_io->next_event() : std::nullopt;
        if (wire_deadline && (!gate_event || *wire_deadline < *gate_event)) gate_event = wire_deadline;
        if (!device_event && !patrol && !gate_event && !limit) return false;
        if (thermal) {
            const auto next = thermal->next_sample();
            if (next && *next <= std::numeric_limits<U>::max() - origin) {
                const U tick = origin + *next;
                if ((!limit || tick <= *limit) && (!device_event || tick <= device_event->value) &&
                    (!patrol || tick <= *patrol) && (!gate_event || tick <= *gate_event)) {
                    if (events.now().value < tick) events.advance_idle_to(Tick{tick});
                    thermal->sample(*next);
                    if (retention) thermal->apply_temperature(*retention, tick, bounded_retention.value_or(true));
                    observe_sensor();
                    if (follow_patrol && collect_patrol()) pump();
                    return true;
                }
            }
        }
        if (gate_event && (!limit || *gate_event <= *limit) &&
            (!device_event || *gate_event <= device_event->value) && (!patrol || *gate_event <= *patrol)) {
            if (events.now().value < *gate_event) events.advance_idle_to(Tick{*gate_event});
            if (wire_deadline && *wire_deadline <= events.now().value) {
                if (trace_output.is_open()) trace_output << "WIRE-TIMEOUT " << events.now().value - origin << ' '
                                                        << held->value - origin << '\n';
                throw std::runtime_error("thermal admission timeout: severe mode still holds a local command");
            }
            thermal_io->service(events.now().value, send_io);
            return true;
        }
        if (patrol && (!device_event || *patrol <= device_event->value)) {
            if (limit && *limit < *patrol) return false;
            if (events.now().value < *patrol) events.advance_idle_to(Tick{*patrol});
            if (collect_patrol()) pump();
            return true;
        }
        return device_event && (!limit || device_event->value <= *limit) && events.run_next();
    };
    auto drain_device = [&] {
        if (!thermal) { events.run(); return; }
        // Keep the thermal sampling grid and all NAND energy accounting active
        // while settling work that was already eligible at entry.
        while (events.next_time() || (thermal_io && (thermal_io->pending() || host.oldest_held_handoff())))
            require(step_clock(std::nullopt, false), "thermal admission cannot drain");
    };

    host.start_incremental();
    for (const auto& [first, block] : blocks) {
        for (U page = first; page <= block.last; page += stride) {
            GlobalRequest w{GlobalRequestId{next_id++}, Op::Write,
                            GlobalByteAddress{page * page_size}, page_size, 1};
            if (payload) w.write_payload = payload->initial(page, ocp_replay_image ? &full_block_image : nullptr);
            if (ocp_replay_image) host_mirror.emplace(page, w.write_payload);
            w.not_before = Tick{events.now().value + 1};
            host.submit(w);
            events.run();
            require(host.workload_success(), "backing program failed");
        }
    }
    origin = events.now().value;
    const U initial_programs = device.statistics().programs;
    if (thermal && retention) thermal->apply_temperature(*retention, origin, bounded_retention.value_or(true));
    observe_sensor();
    // Setup is at reference temperature. Reference-age offsets describe an
    // already-powered image; measured installation instead keeps the actual
    // first successful program on each source block as its epoch.
    if (retention) for (auto& [first, block] : blocks) {
        const U lane = die_of(first);
        if (!age_from_program) block.oldest_program_age += retention->age(lane, origin);
        if ((retention_history || age_from_program) && trace_output.is_open())
            trace_output << "IMAGE-AGE " << first << ' ' << origin << ' ' << std::fixed << std::setprecision(0)
                         << retention->age(lane, origin) - block.oldest_program_age << std::defaultfloat << std::setprecision(6) << '\n';
        retention->arm(lane, first, block.oldest_program_age);
    }
    initializing = false;
    if (collect_patrol()) pump();
    std::cout << "READY " << frames << std::endl;
    auto enqueue_wave = [&](std::istringstream& in, std::optional<U> group) {
        std::string value;
        require(bool(in >> value), "missing request count");
        const U count = strict_decimal(value, 8192);
        require(count > 0, "empty read phase");
        std::set<U> seen;
        for (U j = 0; j < count; ++j) {
            require(bool(in >> value), "missing request address");
            const U address = strict_decimal(value, max_pages * page_size - 1);
            require(bool(in >> value), "missing request size");
            const U size = strict_decimal(value, page_size);
            const bool legal_range = ftl
                ? (size && size % host_unit_bytes == 0 && address % host_unit_bytes == 0 &&
                   address % page_size + size <= page_size)
                : ((size == 2048 && address % 2048 == 0) || (size == page_size && address % page_size == 0));
            require(legal_range &&
                    pages.contains(address / page_size) && seen.insert(address / page_size).second,
                    "bad or repeated phase request");
            queue.push_back({address, size, group});
        }
        require(!(in >> value), "extra request input");
        return count;
    };
    auto emit_page = [&](const Completion& page) {
        const auto& [r, ready, data, error] = page;
        if (r.group) std::cout << (error.empty() ? "ASYNC-PAGE " : "ASYNC-PAGE-ERROR ") << *r.group << ' ';
        else std::cout << (error.empty() ? "PAGE " : "PAGE-ERROR ");
        std::cout << r.address << ' ' << r.size << ' ' << ready;
        if (!error.empty()) std::cout << ' ' << error;
        else if (payload) {
            std::cout << ' ';
            payload->emit(std::cout, data);
        }
        std::cout << '\n';
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string op, value;
        require(bool(in >> op), "empty command");
        if (op == "QUIT") break;
        if (op == "BEGIN") {
            require(!(in >> value), "bad BEGIN");
            senses = repeated = 0;
            sensed.clear();
        } else if (op == "MAINT") {
            require(!(in >> value), "bad MAINT");
            std::cout << "MAINT " << refreshes << ' ' << write_time << std::endl;
            continue;
        } else if (ftl && op == "FTL") {
            require(!(in >> value), "bad FTL");
            std::cout << "FTL " << refreshes << ' ' << copy_reads << ' ' << copy_programs << ' '
                      << copy_erases << ' ' << copy_senses << ' '
                      << std::count(writing.begin(), writing.end(), true) << std::endl;
            continue;
        } else if (ftl && (op == "MAP" || op == "MEDIA-MAP")) {
            require(bool(in >> value), "missing logical page");
            const U page = strict_decimal(value, max_pages - 1);
            require(!(in >> value) && pages.contains(page), "bad logical page");
            const U first = block_first(page);
            const auto& block = blocks.at(first);
            if (ocp_replay_image && !block.unavailable.empty()) {
                std::cout << op << "-ERROR " << page << ' ' << block.unavailable << std::endl;
                continue;
            }
            const auto address = map.map(GlobalByteAddress{target_address(page * page_size, first, block.physical)});
            if (op == "MEDIA-MAP") {
                const auto p = device.physical_address(address);
                std::cout << op << ' ' << page << ' ' << block.generation << ' ' << p.channel << ' ' << p.die
                          << ' ' << p.bank << ' ' << p.block << ' ' << p.page << std::endl;
                continue;
            }
            const auto target = device.layout().logical_view(address);
            const auto& b = target.block;
            std::cout << "MAP " << page << ' ' << block.generation << ' ' << b.channel << ' ' << b.die
                      << ' ' << b.bank << ' ' << b.block << ' ' << target.page << std::endl;
            continue;
        } else if (ftl && op == "REPLAY-BUFFER") {
            require(!(in >> value), "bad REPLAY-BUFFER");
            std::cout << op << ' ' << host.retained().size() * host_unit_bytes << ' '
                      << host.retained().capacity() * host_unit_bytes << std::endl;
            continue;
        } else if (ftl && op == "CECC") {
            require(!(in >> value), "bad CECC");
            std::cout << op << ' ' << cecc_generated << ' ' << cecc_received << ' ' << cecc_refreshes << std::endl;
            continue;
        } else if (ftl && op == "READ-RECOVERY") {
            require(!(in >> value), "bad READ-RECOVERY");
            std::cout << op << ' ' << read_errors << ' ' << retry_delivered << ' ' << retried << ' '
                      << uecc_delivered << ' ' << aborted_copies << ' ' << supplemental_senses << std::endl;
            continue;
        } else if (ftl && op == "READ-LIMIT") {
            require(bool(in >> value), "READ-LIMIT needs a logical page");
            const U page = strict_decimal(value, max_pages - 1);
            require(!(in >> value) && pages.contains(page), "bad READ-LIMIT page");
            std::cout << op << ' ' << threshold << ' ' << disturb_headroom << ' ' << recovery_headroom
                      << ' ' << blocks.at(block_first(page)).demand_limit << std::endl;
            continue;
        } else if (wordlines && op == "WL-DISTURB") {
            require(!(in >> value), "bad WL-DISTURB");
            std::cout << op << ' ' << wordlines->threshold() << ' ' << wl_observations << ' ' << wl_foreground
                      << ' ' << wl_copy << ' ' << wl_commits << ' ' << wl_peak << std::endl;
            continue;
        } else if (ftl && op == "RECOVERY") {
            require(!(in >> value), "bad RECOVERY");
            const auto& stats = host.statistics();
            std::cout << op << ' ' << injected_failures << ' ' << stats.recovery_tasks << ' ' << stats.replay_passes
                      << ' ' << stats.replay_commands << ' ' << device.statistics().programs - initial_programs
                      << ' ' << copy_programs << std::endl;
            continue;
        } else if (ftl && op == "HBM-STAGE") {
            require(!(in >> value), "bad HBM-STAGE");
            std::cout << op << ' ' << mem.stacks << ' ' << mem.channels_per_stack << ' '
                      << mem.pseudo_channels_per_channel << ' ' << mem.burst_bytes() << ' '
                      << mem.effective_interleave_bytes() << ' ' << mem.capacity_bytes;
            for (const auto& lane : staging_lanes) {
                // OnlineHbm has at most one outstanding burst per lane. Report
                // only elapsed busy time if an observer polls during that burst.
                const U remaining = lane.end > events.now().value ? lane.end - events.now().value : 0;
                std::cout << ' ' << lane.bursts << ' ' << lane.reserved_ps - remaining;
            }
            std::cout << std::endl;
            continue;
        } else if (ftl && op == "CAPACITY") {
            require(!(in >> value), "bad CAPACITY");
            const U block_bytes = pages_per_block * page_size;
            const U exported = g.channel_bytes() * g.host_channels;
            const U app = max_pages * page_size;
            const U host_reserve = pool ? pool_size * channels * dies * block_bytes : exported - app;
            const U hidden = U(g.spare_blocks_per_bank) * channels * dies * banks * block_bytes;
            std::cout << op << ' ' << exported << ' ' << app << ' ' << host_reserve << ' '
                      << exported - app - host_reserve << ' ' << hidden << ' ' << exported + hidden
                      << ' ' << page_size << ' ' << block_bytes << ' ' << channels << ' ' << dies
                      << ' ' << banks << ' ' << grade << std::endl;
            continue;
        } else if (pool && op == "POOL") {
            require(!(in >> value), "bad POOL");
            const auto inventory = pool->inventory();
            const U aperture = max_pages / g.pages_per_block;
            const U capacity = g.channel_dlus() * g.host_channels / g.pages_per_block;
            std::cout << "POOL " << inventory.live << ' ' << inventory.free << ' ' << inventory.in_flight << ' '
                      << inventory.provisioned << ' ' << aperture << ' ' << capacity << ' '
                      << capacity - aperture - inventory.provisioned << std::endl;
            continue;
        } else if (ftl && op == "RETIRED-SLOTS") {
            require(!(in >> value), "bad RETIRED-SLOTS");
            std::cout << op << ' ' << retired_destinations.size();
            for (const U slot : retired_destinations) std::cout << ' ' << slot;
            std::cout << std::endl;
            continue;
        } else if (ftl && op == "WEAR") {
            require(!(in >> value), "bad WEAR");
            U erases = 0, max_erases = 0;
            for (const auto& [_, count] : wear) {
                erases += count;
                max_erases = std::max(max_erases, count);
            }
            std::cout << "WEAR " << wear.size() << ' ' << erases << ' ' << max_erases << std::endl;
            continue;
        } else if (ftl && op == "RD-PHYS") {
            require(!(in >> value), "bad RD-PHYS");
            std::cout << "RD-PHYS " << physical_senses - copy_senses << ' ' << copy_senses << ' '
                      << physical_senses << ' ' << max_epoch_senses << ' ' << epochs_at_trigger << ' '
                      << epochs_over_trigger << ' ' << senses_over_trigger << std::endl;
            continue;
        } else if (retention && op == "RET") {
            require(!(in >> value), "bad RET");
            std::cout << "RET " << retention_notices << ' ' << retention_refreshes << ' '
                      << disturb_refreshes << ' ' << both_refreshes << std::endl;
            continue;
        } else if (retention && op == "HBM-EPOCHS") {
            require(!(in >> value), "bad HBM-EPOCHS");
            std::cout << "HBM-EPOCHS " << hbm.clock_rebases() << std::endl;
            continue;
        } else if (retention && op == "RET-CLOCK") {
            require(!(in >> value), "bad RET-CLOCK");
            std::cout << "RET-CLOCK " << (!thermal ? "input" : bounded_retention.value_or(true) ? "bounded" : "sampled")
                      << std::endl;
            continue;
        } else if (retention && op == "RET-LATE") {
            require(!(in >> value), "bad RET-LATE");
            std::ostringstream equivalent_ps;
            equivalent_ps << std::fixed << std::setprecision(0) << worst_overrun_ps;
            std::cout << "RET-LATE " << refreshes << ' ' << late_commits << ' ' << equivalent_ps.str() << std::endl;
            continue;
        } else if (thermal_io && op == "THERM-IO") {
            require(!(in >> value), "bad THERM-IO");
            const auto mode = thermal_io->sensor.mode();
            const bool trip = mode == HbfThermalAdmission::Mode::Severe || mode == HbfThermalAdmission::Mode::Shutdown;
            std::cout << "THERM-IO " << HbfPageIoGate::name(mode) << ' ' << trip << ' '
                      << thermal_io->sensor.trip_latched() << ' ' << thermal_io->foreground << ' '
                      << thermal_io->copies << ' ' << thermal_io->delayed << ' ' << thermal_io->wait_sum
                      << ' ' << thermal_io->max_wait << ' ' << thermal_io->pending() << std::endl;
            continue;
        } else if (thermal && op == "THERM") {
            require(bool(in >> value) && !(in >> token), "THERM requires a physical layer");
            const auto layer = strict_decimal(value, thermal->layers() - 1);
            const auto& counts = thermal->counts(layer);
            std::cout << "THERM " << layer << ' ' << thermal->sampled_at() << ' '
                      << std::setprecision(14) << thermal->sampled_mc(layer) << ' '
                      << counts[0] << ' ' << counts[1] << ' ' << counts[2] << std::endl;
            continue;
        } else if (retention && op == "TEMP") {
            require(!thermal, "TEMP conflicts with the thermal profile");
            std::string die, mc;
            require(bool(in >> value >> die >> mc), "TEMP requires channel die temperature-mC");
            require(!(in >> token), "extra TEMP input");
            const U lane = strict_decimal(value, g.host_channels - 1) * dies + strict_decimal(die, dies - 1);
            const U temperature = strict_decimal(mc, 105'000);
            if (collect_patrol()) pump();
            retention->temperature(lane, events.now().value, temperature);
        } else if (ftl && op == "DRAIN") {
            require(!(in >> value), "bad DRAIN");
            // Snapshot barrier: settle currently due work without following
            // recurring deadlines indefinitely into the future.
            if (collect_patrol()) pump();
            drain_device();
            require(maintenance_requests.empty() && payload_reads.empty() && !hbm.resident_bursts() &&
                    host.activity().drained() && device.activity().drained(),
                    "maintenance did not drain");
        } else if (op == "WAIT") {
            require(bool(in >> value), "missing GPU interval");
            const auto ticks = strict_decimal(value, retention || thermal ? 1'000'000'000'000'000'000 : 1'000'000'000'000);
            require(!(in >> value), "bad WAIT");
            if (ftl) {
                const Tick until{checked_add(events.now().value, checked_add(ticks, 1))};
                while (step_clock(until.value)) {}
                if (events.now() < until) events.advance_idle_to(until);
            } else {
                events.schedule_at(Tick{events.now().value + ticks + 1}, EventPhase::Completion, [] {});
                events.run();
            }
        } else if (ftl && op == "OFFER") {
            require(bool(in >> value), "OFFER needs a group tag");
            const U group = strict_decimal(value, std::numeric_limits<U>::max());
            require(!offered_groups.contains(group), "duplicate outstanding offer tag");
            offered_groups.emplace(group, enqueue_wave(in, group));
            policy = "rolling";
            collect_patrol();
            pump();
            std::cout << "OFFER " << group << ' ' << events.now().value - origin << std::endl;
            continue;
        } else if (ftl && op == "POLL") {
            require(bool(in >> value) && !(in >> token), "POLL needs NEXT or a workload timestamp");
            std::optional<U> until;
            if (value != "NEXT") {
                until = checked_add(origin, strict_decimal(value, std::numeric_limits<U>::max() - origin));
                require(*until >= events.now().value, "POLL time precedes current clock");
            }
            while (offered_completions.empty() && (until || !offered_groups.empty())) {
                if (step_clock(until)) continue;
                require(until.has_value(), "offered demand deadlock");
                if (events.now().value < *until) events.advance_idle_to(Tick{*until});
                break;
            }
            const auto count = offered_completions.size();
            while (!offered_completions.empty()) {
                const auto& page = offered_completions.front();
                emit_page(page);
                const U group = *page.request.group;
                if (--offered_groups.at(group) == 0) offered_groups.erase(group);
                offered_completions.pop_front();
            }
            std::cout << "POLL " << events.now().value - origin << ' ' << count << std::endl;
            continue;
        } else if (op == "READ") {
            require(bool(in >> policy) && (policy == "wave" || policy == "rolling" || policy == "bank"),
                    "bad issue policy");
            require(offered_groups.empty(), "poll outstanding offers before a synchronous READ");
            const U count = enqueue_wave(in, std::nullopt);
            const U old_senses = senses, old_repeated = repeated, old_cross_batch = cross_batch;
            completions.clear();
            peak = 0;
            collect_patrol();
            pump();
            if (ftl) {
                while (completions.size() < count) require(step_clock(std::nullopt), "demand deadlock");
            } else events.run();
            require(completions.size() == count && queue.empty() && !busy && pending.empty() &&
                    sense_reservations.empty() &&
                    (ftl || (!hbm.resident_bursts() && host.activity().drained() && device.activity().drained())),
                    "phase did not drain");
            for (const auto& page : completions) emit_page(page);
            std::cout << "READ " << events.now().value - origin << ' ' << senses - old_senses
                      << ' ' << repeated - old_repeated << ' ' << cross_batch - old_cross_batch
                      << ' ' << peak << std::endl;
            continue;
        } else {
            throw std::runtime_error("unknown command");
        }
        std::cout << op << ' ' << events.now().value - origin << std::endl;
    }
    require(offered_groups.empty(), "uncollected offered page results at exit");
    if (ftl) {
        drain_device();
        require(maintenance_requests.empty() && payload_reads.empty() && !hbm.resident_bursts() &&
                host.activity().drained() && device.activity().drained(),
                "maintenance did not drain on exit");
    }
    require(!busy && pending.empty(), "undrained server");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
