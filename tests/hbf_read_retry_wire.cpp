#include "hbf_eventlab/host/host_driver.hpp"
#include "hbf_eventlab/policies/round_robin_interleaver.hpp"
#include "hbf_eventlab/runtime/device_driver.hpp"
#include <algorithm>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace hbf_eventlab;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void verify(std::vector<ReadFault> faults, unsigned budget, std::string expected_failure,
            ReadHintMode hints) {
    Geometry geometry{1,1,1,8,4,1};
    StaticDeviceDescription desc{geometry,{256,8,false,true},{256,Tick{10000000},geometry.block_group_dlus()}};
    EventQueue events;
    DeviceDriver device(desc,{},events);
    RoundRobinInterleaver inter({},1,geometry.channel_bytes());
    HostConfiguration config;
    config.writes=WriteCommandMode::Burst4096;
    config.hints=hints;
    HostDriver host(device,events,inter,config);
    host.set_read_retry_budget(budget);

    std::vector<std::uint8_t> device_stages,host_stages;
    std::vector<std::pair<GlobalByteAddress,DataToken>> sectors;
    std::vector<GlobalCompletion> completions;
    std::set<std::uint64_t> command_ids;
    std::size_t generated=0,received=0;
    bool tracking=false;
    device.set_read_fault([&](const ReadOperation& op) -> ReadFault {
        if (!tracking || op.physical.byte_offset!=0) return {};
        check(command_ids.insert(op.command.value).second,"retry reused an outstanding command ID");
        device_stages.push_back(op.retry_stage);
        if (generated<faults.size()) return faults[generated++];
        return {};
    });
    host.set_read_error_handler([&](GlobalRequestId id, GlobalByteAddress address,const ReadResponse& rr,
                                    std::uint8_t stage,bool retry) {
        check(id.value==2 && address.value==0 && !rr.data,"invalid read exposed stale data or changed sector");
        const auto& expected=faults.at(received);
        check(rr.status==expected.status && rr.user_info==expected.user_info,"RUSER did not cross return path");
        check(stage==(received==0 ? 0 : faults.at(received-1).user_info),"sent stage changed");
        check(retry==(rr.status==ReadStatus::RetryRequired && received<budget),"wrong host retry decision");
        check(command_ids.contains(rr.command.value),"response was not paired to a sensed command");
        ++received;
    });
    host.set_trace([&](const HostTrace& t) {
        if (tracking && t.op==Op::Read && t.retry_stage && std::string(t.action)=="handoff")
            host_stages.push_back(t.retry_stage);
    });
    host.set_read_sector_handler([&](GlobalRequestId id,GlobalByteAddress address,DataToken token) {
        check(id.value==2 && token==token_for(9,address),"invalid payload token");
        sectors.emplace_back(address,token);
    });
    host.set_completion_handler([&](const GlobalCompletion& c) { completions.push_back(c); });
    host.start_incremental();
    host.submit(GlobalRequest{GlobalRequestId{1},Op::Write,GlobalByteAddress{0},4096,9});
    events.run();
    check(completions.size()==1 && completions[0].result.state==LogicalResult::Success,"initialization failed");
    tracking=true;
    GlobalRequest page{GlobalRequestId{2},Op::Read,GlobalByteAddress{0},4096};
    page.not_before=events.now();
    page.expected_content=9;
    host.submit(page);
    events.run();
    check(host.activity().drained() && device.activity().drained(),"stale attempts or data leases");
    check(completions.size()==2 && completions.back().result.remaining==0,"wrong global completion count");
    check(completions.back().result.reason==expected_failure,"wrong global failure reason");
    check(completions.back().result.failed==unsigned(!expected_failure.empty()),"wrong failed sector count");
    check(generated==faults.size() && received==faults.size(),"missing device or host status");
    std::vector<std::uint8_t> expected_stages{0};
    for (std::size_t i=0;i<faults.size() && i<budget && faults[i].status==ReadStatus::RetryRequired;++i)
        expected_stages.push_back(faults[i].user_info);
    check(device_stages==expected_stages,"retry never sensed the same sector and actual ARUSER");
    check(std::equal(host_stages.begin(),host_stages.end(),expected_stages.begin()+1,expected_stages.end()),
          "host did not hand each retry off over the link");
    std::set<std::uint64_t> addresses;
    for (const auto& [sector,token]:sectors) check(addresses.insert(sector.value).second,"double-delivered a sector");
    check(addresses.size()==(expected_failure.empty()?64:63),"other sectors incomplete or failed sector delivered");
    check(addresses.contains(0)==expected_failure.empty(),"terminal failed read leaked a valid token");
}
}

int main() {
    const ReadFault stage5{ReadStatus::RetryRequired,5},stage2{ReadStatus::RetryRequired,2};
    const ReadFault permanent{ReadStatus::UncorrectableRefresh,2};
    for (auto hints : {ReadHintMode::AllRegular,ReadHintMode::TailBatch}) {
        verify({stage5,stage2},2,"",hints);
        verify({stage5,stage2},1,"ReadRetryBudgetExhausted",hints);
        verify({stage5},0,"ReadRetryBudgetExhausted",hints);
        verify({permanent},3,"ReadStatus:4",hints);
        verify({stage5,permanent},3,"ReadStatus:4",hints);
    }
    std::cout << "Ten wire recovery scenarios matched statuses, retry stages, original sectors, and terminal outcomes.\n";
}
