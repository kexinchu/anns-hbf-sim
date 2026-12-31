#include "mqsim_nand.hpp"
#include <memory>
#include <stdexcept>
#include <ssd/TSU_Base.h>

// The vendor exposes global engine/TSU singletons. SG3 runs one serial
// discrete-event loop per process. Do not run multiple simulations in a thread pool.
namespace mqsim_nand {
namespace {
using namespace SSD_Components;
using namespace NVM::FlashMemory;

// This sink replaces just the ONFI transfer. HBF already accounts for the
// Core/decoder/UCIe path and the GPU FTL has supplied the physical addresses.
struct Capture final : NVM_PHY_ONFI_NVDDR2 {
    Capture() : NVM_PHY_ONFI_NVDDR2("hbf.sink", nullptr, 1, 1, 1, 32) {}
    std::vector<unsigned> indices;
    void Send_command_to_chip(std::list<NVM_Transaction_Flash*>& batch) override {
        for (auto* tx : batch) indices.push_back(static_cast<unsigned>(tx->LPA));
    }
};

struct ReadTSU final : TSU_Base {
    explicit ReadTSU(Capture& sink)
        : TSU_Base("hbf.tsu", nullptr, &sink, Flash_Scheduling_Type::OUT_OF_ORDER,
                   1, 1, 1, 32, false, false, 0, 0, 0) { Simulator->Reset(); }
    void issue(Flash_Transaction_Queue& queue) {
        if (!issue_command_to_chip(&queue, nullptr, Transaction_Type::READ, false))
            throw std::logic_error("MQSim refused a ready read");
    }
    // We invoke the vendor's per-die selector synchronously. There is no
    // asynchronous NVMe submission or SSD controller scheduling in this path.
    void Schedule() override {}
    bool service_read_transaction(Flash_Chip*) override { return false; }
    bool service_write_transaction(Flash_Chip*) override { return false; }
    bool service_erase_transaction(Flash_Chip*) override { return false; }
    void Validate_simulation_config() override {}
    void Start_simulation() override {}
    void Execute_simulator_event(MQSimEngine::Sim_Event*) override {}
};
}

std::vector<unsigned> select(std::span<const Candidate> candidates) {
    if (candidates.empty()) return {};
    static Capture sink;
    static ReadTSU tsu(sink);
    static std::vector<NVM_Transaction_Flash_RD> tx;
    tx.clear();
    tx.reserve(candidates.size());
    Flash_Transaction_Queue queue;
    for (auto [plane, page] : candidates) {
        if (plane >= 32 || page >= 256) throw std::invalid_argument("invalid MQSim lane/page");
        auto& read = tx.emplace_back(Transaction_Source_Type::USERIO, 0, 4096, tx.size(), tx.size(),
            Physical_Page_Address(0, 0, 0, plane, 0, page), nullptr, 0, nullptr, 255, 0);
        queue.push_back(&read);
    }
    sink.indices.clear();
    tsu.issue(queue);
    return sink.indices;
}

std::uint64_t sense_ps(std::uint64_t configured_ps, unsigned page, bool multiplane) {
    // SLC selects a single latency class, not a claim about the physical cells.
    // Zero ONFI R/B delays, because the host protocol is modelled separately.
    if (!configured_ps || configured_ps % 1000 || page >= 256)
        throw std::invalid_argument("MQSim requires whole ns and a valid page");
    static std::unique_ptr<Flash_Chip> chip;
    static std::uint64_t last_ps = 0;
    if (configured_ps != last_ps) {
        sim_time_type read = configured_ps / 1000, program = 100000;
        chip = std::make_unique<Flash_Chip>("hbf.timing", 0, 0, Flash_Technology_Type::SLC,
            1, 1, 1, 256, &read, &program, 1000000, 0, 0, 0, 0, 0);
        last_ps = configured_ps;
    }
    return chip->Get_command_execution_latency(
        multiplane ? CMD_READ_PAGE_MULTIPLANE : CMD_READ_PAGE, page) * 1000;
}
}
