// Isolated, mutable EventLab medium. Same-plane interference fixture only.
// No FTL, Core, HBF data transfers, or changes to SG3's read-only image.
#include "sg3_profile.hpp"
#include "hbf_eventlab/runtime/nand_media_state.hpp"
#include "hbf_eventlab/runtime/device_runtime_state.hpp"
#include "hbf_eventlab/infrastructure/event_queue.hpp"
#include <deque>
#include <iostream>
#include <limits>

using namespace hbf_eventlab;
struct MixedRequest {
    unsigned id;
    Tick arrival;
    PhysicalNandAddress address;
    char type;
};

int main(int argc,char** argv) try {
    if (argc!=2 || std::string(argv[1]).size()!=1 || *argv[1]<'2' || *argv[1]>'4')
        throw std::invalid_argument("expected read latency in us");
    NandMediaState medium(sg3::geometry);
    DeviceRuntimeState runtime;
    EventQueue events;
    auto timing = sg3::read_config(*argv[1]-'0',false).media_timing;
    timing.program = Tick{100000000};
    timing.erase = Tick{1000000000};
    std::map<BankKey,std::deque<MixedRequest>> pending;
    std::function<void(BankKey)> issue = [&](BankKey key) {
        auto& fifo = pending[key];
        if (!runtime.available(key) || fifo.empty()) return;
        auto op = fifo.front();
        fifo.pop_front();
        auto kind = op.type=='R' ? MediaOperationKind::Read :
            op.type=='P' ? MediaOperationKind::Program : MediaOperationKind::Erase;
        auto cost = op.type=='R' ? timing.sense : op.type=='P' ? timing.program : timing.erase;
        auto t = events.now();
        auto ticket = runtime.acquire(key,kind,t);
        events.schedule_at(Tick{t.value+cost.value},EventPhase::Completion,[&,op,key,ticket,t]{
            if (op.type=='P') {
                PageData payload{};
                payload[0] = DataToken{op.id};
                medium.program(op.address,payload);
            } else if (op.type=='E') medium.erase(block_of(op.address));
            auto* page = medium.read(op.address);
            auto lpa = page ? (*page)[0].value : std::numeric_limits<std::uint64_t>::max();
            std::cout << op.id << ',' << t.value << ',' << events.now().value << ",1," << lpa << '\n';
            runtime.release(key,ticket);
            issue(key);
        });
    };
    std::cout << "id,start,ready,width,lpa\n";
    unsigned id, die, lane, block, row, group;
    std::uint64_t arrival;
    char type;
    while (std::cin>>id) {
        if (!(std::cin>>arrival>>die>>lane>>block>>row>>group>>type) || group!=id ||
            (type!='R' && type!='P' && type!='E') || die>=4 || lane>=32 || block>=2 || row>=256)
            throw std::invalid_argument("invalid single-plane fixture");
        MixedRequest op{id,Tick{arrival},{0,die,lane,block,row,0},type};
        events.schedule_at(op.arrival, EventPhase::Arrival,[&,op]{
            auto k = bank_of(op.address);
            pending[k].push_back(op);
            issue(k);
        });
    }
    if (!std::cin.eof()) throw std::invalid_argument("bad input");
    events.run();
    if (pending.empty() || runtime.active()) throw std::logic_error("undrained fixture");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
