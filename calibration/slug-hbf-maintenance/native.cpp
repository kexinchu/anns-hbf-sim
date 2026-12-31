// Exercise the vendor-independent MQSim maintenance extension without the local FTL.
#include <hbfsim/mqsim_online.hpp>
#include <hbfsim/profile.hpp>
#include <hbfsim/protocol.hpp>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Engine = hbfsim::MqsimOnlineEngine;
using Failure = hbfsim::MqsimMaintenanceFailurePoint;
using State = hbfsim::MqsimMaintenanceState;
using Status = hbfsim::MqsimMaintenanceStatus;
using U = std::uint64_t;

const char* label(State s) {
    switch (s) {
        case State::Due: return "Due";
        case State::Queued: return "Queued";
        case State::Read: return "Read";
        case State::ProgramDest: return "ProgramDest";
        case State::Commit: return "Commit";
        case State::RetireOld: return "RetireOld";
        case State::ReclaimErase: return "ReclaimErase";
        case State::Done: return "Done";
        case State::Failed: return "Failed";
    }
    throw std::logic_error("unknown state");
}

void check(bool value,const char* msg) {
    if (!value) throw std::runtime_error(msg);
}

void read(Engine& eng, U id, U page) {
    U t=eng.current_time_ns();
    eng.submit({.request_id=id,.sequence=id,.arrival_ns=t,.logical_address=page*4096,.bytes=4096,
                .operation=static_cast<std::uint32_t>(hbfsim::RequestOperation::Read)});
    auto c=eng.run_next_completion();
    check(c && c->request_id==id && c->status==static_cast<std::uint32_t>(hbfsim::RequestStatus::Ready),"read did not complete successfully");
    std::cout<<"R "<<id<<' '<<page<<' '<<t<<' '<<c->modeled_completion_ns<<' '<<c->status<<'\n';
}

hbfsim::MqsimMaintenanceCompletion maintain(Engine& eng,U id,Failure fault,bool reclaim) {
    U t=eng.current_time_ns();
    eng.submit_maintenance({.request_id=id,.parent_id=id+1000,.due_ns=t,.deadline_ns=t+10000000,
        .logical_page=0,.channel=0,.chip=0,.die=0,.plane=0,.plane_is_exact=true,
        .reclaim_invalid_source_block=reclaim,.failure_point=fault});
    while (eng.pending_maintenance()) {
        auto request=eng.run_next_completion_until(eng.current_time_ns()+1000000);
        check(!request,"unexpected concurrent demand");
    }
    auto all=eng.take_maintenance_completions();
    check(all.size()==1 && all[0].request_id==id,"missing completion");
    auto c=all[0];
    std::cout<<"J "<<id<<' '<<static_cast<unsigned>(c.status)<<' '<<c.source_version<<' '<<c.committed_version
             <<' '<<c.mapping_committed<<' '<<c.source_retired<<' '<<c.erase_completed<<' '
             <<c.enqueue_ns<<' '<<c.start_ns<<' '<<c.end_ns;
    for (auto tx:c.transaction_ids) std::cout<<' '<<tx;
    std::cout<<'\n';
    for (auto& e:eng.take_maintenance_events()) {
        check(e.request_id==id,"event owner mismatch");
        std::cout<<"E "<<id<<' '<<label(e.state)<<' '<<e.time_ns<<' '<<e.transaction_id
                 <<' '<<e.source_block<<' '<<e.source_page<<' ';
        if(e.destination_block) std::cout<<*e.destination_block<<' '<<*e.destination_page;
        else std::cout<<"-1 -1";
        std::cout<<'\n';
    }
    return c;
}
}

int main(int argc,char** argv) {
    check(argc==5,"usage: native nominal-profile tprog-ns pages-per-block program-fault");
    auto p=hbfsim::load_profile(argv[1]);
    p.capacity_bytes=1ULL<<30;
    p.page_bytes=4096;
    p.channels=1; p.dies_per_channel=1; p.planes_per_die=1;
    p.pages_per_block=std::stoul(argv[3]);
    p.queue_depth=4; p.aggregate_bandwidth_bytes_per_s=1ULL<<40; p.hbm_cache_bytes=0;
    p.nand_technology=hbfsim::NandTechnology::Slc;
    p.read_latency_ns=p.page_read_latency_lsb_ns=p.page_read_latency_csb_ns=
        p.page_read_latency_msb_ns=p.page_read_latency_tsb_ns=2720;
    p.program_latency_ns=20000; // adapter uses only this field to derive tBERS = 200,000 ns
    p.page_program_latency_lsb_ns=p.page_program_latency_csb_ns=p.page_program_latency_msb_ns=
        p.page_program_latency_tsb_ns=std::stoull(argv[2]);
    hbfsim::validate_profile(p);
    Engine eng(p);
    read(eng,1,0);
    read(eng,2,4096); // advance the one-page physical block's allocation frontier
    bool fail=std::stoi(argv[4])!=0;
    hbfsim::MqsimMaintenanceCompletion failed{};
    if (fail) {
        failed=maintain(eng,100,Failure::Program,true);
        check(failed.status==Status::FailedProgram&&!failed.mapping_committed&&!failed.source_retired,
              "failed destination became authoritative");
        read(eng,3,0);
    }
    auto success=maintain(eng,101,Failure::None,true);
    check(success.mapping_committed && success.source_retired && success.committed_version==success.source_version+1,
          "successful publication/retirement missing");
    if (fail) check(success.source_version==failed.source_version,"source changed before retry");
    read(eng,4,0);
    // A native metadata snapshot is not exposed. A separately logged failing READ maintenance
    // probes the current source version and location without modifying that mapping.
    auto probe=maintain(eng,102,Failure::Read,false);
    check(probe.status==Status::FailedRead && !probe.mapping_committed &&
          probe.source_version==success.committed_version,"post-publication mapping witness mismatch");
}
