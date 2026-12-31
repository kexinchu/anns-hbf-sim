// Independent microtrace runner. Links the upstream engine and chip only.
// The fixture supplies *expected* command bundles, never SG3's chosen groups
// or measured service times. Die serialization is the harness boundary.
#include <array>
#include <deque>
#include <map>
#include <set>
#include <stdexcept>
#include <iostream>
#include <nvm_chip/flash_memory/Flash_Chip.h>

namespace {
using namespace NVM::FlashMemory;
struct Batch {
    Flash_Command command;
    std::vector<unsigned> ids;
    sim_time_type begin = 0, received = 0;
};
struct Driver final : MQSimEngine::Sim_Object {
    Flash_Chip& chip;
    std::map<unsigned, Batch> batches;
    std::array<std::deque<Batch*>, 4> pending;
    std::array<Batch*, 4> active{};
    std::vector<std::pair<sim_time_type,Batch*>> arrivals;
    sim_time_type origin = 0;
    unsigned completed = 0;
    static inline Driver* instance = nullptr;

    explicit Driver(Flash_Chip& c) : Sim_Object("native.driver"), chip(c) {
        instance = this;
        chip.Connect_to_chip_ready_signal([](Flash_Chip*, Flash_Command* cmd) {
            instance->ready(cmd);
        });
    }
    void load() {
        unsigned id, die, lane, block, row, bundle;
        sim_time_type ps, prev = 0;
        char op;
        std::set<unsigned> seen;
        while (std::cin >> id) {
            if (!(std::cin >> ps >> die >> lane >> block >> row >> bundle >> op)
                || die >= 4 || lane >= 32 || block >= 2 || row >= 256 || ps < prev
                || !seen.insert(id).second || (op!='R' && op!='P' && op!='E'))
                throw std::invalid_argument("bad MQSim microtrace");
            if (arrivals.empty()) origin = ps % 1000;
            if (ps % 1000 != origin) throw std::invalid_argument("fractional ns delta");
            prev = ps;
            auto& b = batches[bundle];
            auto& cmd = b.command;
            if (b.ids.empty()) {
                cmd.CommandCode = op=='R' ? CMD_READ_PAGE : op=='P' ? CMD_PROGRAM_PAGE : CMD_ERASE_BLOCK;
            } else {
                if (op!='R' || (cmd.CommandCode!=CMD_READ_PAGE && cmd.CommandCode!=CMD_READ_PAGE_MULTIPLANE))
                    throw std::invalid_argument("only reads can be bundled");
                for (auto& a : cmd.Address)
                    if (a.DieID!=die || a.PageID!=row || a.PlaneID==lane)
                        throw std::invalid_argument("invalid multi-plane bundle");
                cmd.CommandCode = CMD_READ_PAGE_MULTIPLANE;
            }
            b.ids.push_back(id);
            cmd.Address.emplace_back(0,0,die,lane,block,row);
            cmd.Meta_data.push_back({op=='P' ? id : NO_LPA});
            arrivals.emplace_back((ps-origin)/1000,&b);
        }
        if (!std::cin.eof() || arrivals.empty()) throw std::invalid_argument("empty or malformed input");
    }
    void Start_simulation() override {
        for (auto [t,b] : arrivals) Simulator->Register_sim_event(t,this,b);
    }
    void Validate_simulation_config() override {}
    void Execute_simulator_event(MQSimEngine::Sim_Event* ev) override {
        auto* b = static_cast<Batch*>(ev->Parameters);
        auto die = b->command.Address[0].DieID;
        if (!b->received++) pending[die].push_back(b);
        issue(die);
    }
    void issue(unsigned die) {
        if (active[die] || pending[die].empty()) return;
        auto* b = pending[die].front();
        if (b->received != b->ids.size()) throw std::logic_error("bundle looks ahead to a future arrival");
        pending[die].pop_front();
        active[die] = b;
        b->begin = Simulator->Time()*1000+origin;
        auto* cmd = &b->command;
        if (cmd->CommandCode==CMD_PROGRAM_PAGE) {
            chip.StartCMDDataInXfer();
            chip.EndCMDDataInXfer(cmd);
        } else {
            chip.StartCMDXfer();
            chip.EndCMDXfer(cmd);
        }
    }
    void ready(Flash_Command* cmd) {
        const auto die = cmd->Address[0].DieID;
        auto* b = active[die];
        if (!b || &b->command != cmd) throw std::logic_error("unmatched ready signal");
        for (unsigned i=0; i<b->ids.size(); ++i) {
            auto a = cmd->Address[i];
            auto lpa = chip.Get_metadata(die,a.PlaneID,a.BlockID,a.PageID);
            if ((cmd->CommandCode==CMD_READ_PAGE || cmd->CommandCode==CMD_READ_PAGE_MULTIPLANE)
                && lpa!=cmd->Meta_data[i].LPA) throw std::logic_error("inconsistent read");
            std::cout << b->ids[i] << ',' << b->begin << ',' << Simulator->Time()*1000+origin
                      << ',' << b->ids.size() << ',' << lpa << '\n';
            ++completed;
        }
        active[die] = nullptr;
        issue(die);
    }
};
}

int main(int argc, char** argv) try {
    if (argc!=2 || std::string(argv[1]).size()!=1 || *argv[1]<'2' || *argv[1]>'4')
        throw std::invalid_argument("expected tR in microseconds (2, 3 or 4)");
    Simulator->Reset();
    sim_time_type read=(*argv[1]-'0')*1000, program=100000;
    Flash_Chip chip("native.chip",0,0,Flash_Technology_Type::SLC,4,32,2,256,
                    &read,&program,1000000,0,0,0,0,0);
    Driver driver(chip);
    driver.load();
    Simulator->AddObject(&chip);
    Simulator->AddObject(&driver);
    std::cout << "id,start,ready,width,lpa\n";
    Simulator->Start_simulation();
    if (driver.completed!=driver.arrivals.size()) throw std::logic_error("undrained MQSim");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
