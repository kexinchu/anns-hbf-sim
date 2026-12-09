// Functional adapter only. Real EventLab read completion; no GPU performance claim.
#include "hbf_eventlab/runtime/simulation_session.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
namespace el=hbf_eventlab;
using U=std::uint64_t;
int main(int argc,char**argv) { try {
  if(argc!=5)throw std::runtime_error("bridge pages sense_ps reverse_mapping config_path");
  U pages=std::stoull(argv[1]), sense=std::stoull(argv[2]);
  bool reverse=std::stoi(argv[3]);
  if(!pages||pages>64||!sense)throw std::runtime_error("invalid fixture size");
  el::SimulationConfiguration c;
  c.device.geometry.host_channels=1;
  c.execution.media_timing.sense=el::Tick{sense};
  c.execution.read_dispatch.wait=el::Tick{0};
  c.execution.core_bytes_per_ns=32; c.execution.core_propagation=el::Tick{1000};
  c.host.max_resident_fragments=4096;
  el::SimulationSession sim(el::resolve_configuration(c));
  {std::ofstream f(argv[4]);el::write_effective_configuration(f,sim.configuration());}
  std::map<U,U> pending; bool setup=true;
  sim.set_completion_handler([&](const el::GlobalCompletion& r){
    if(r.result.state!=el::LogicalResult::Success)throw std::runtime_error("logical I/O failed");
    if(setup)return;
    U id=r.result.id.value;
    if(!pending.count(id))throw std::runtime_error("unknown completion");
    std::cout<<"{\"type\":\"complete\",\"id\":"<<id<<",\"page\":"<<pending.at(id)
      <<",\"t\":"<<r.at.value<<"}\n";
    pending.erase(id);sim.request_yield();
  });
  auto address=[&](U p){return (reverse?pages-1-p:p)*4096;};
  sim.submit(el::GlobalRequest{el::GlobalRequestId{1},el::Op::Write,
    el::GlobalByteAddress{0},pages*4096,1});
  auto init=sim.advance_until_yield();
  if(!init.run.workload_success)throw std::runtime_error("setup failed");
  setup=false;
  std::cout<<"{\"type\":\"state\",\"t\":"<<sim.now().value<<",\"pending\":0}\n"<<std::flush;
  std::string line;
  while(std::getline(std::cin,line)) {
    std::istringstream in(line);char op;in>>op;
    if(op=='I') {
      U id,p;in>>id>>p;
      if(!in||id<1000||p>=pages||pending.count(id))throw std::runtime_error("bad issue");
      el::GlobalRequest r{el::GlobalRequestId{id},el::Op::Read,el::GlobalByteAddress{address(p)},4096};
      // External producer re-enters at the next tick, never a closed timestamp.
      r.not_before=el::Tick{sim.now().value+1};r.expected_content=1;
      r.offered_at=sim.now();
      auto a=sim.try_submit(r);
      bool ok=a.disposition==el::InputDisposition::Registered;
      if(ok)pending[id]=p;
      std::cout<<"{\"type\":\"admission\",\"id\":"<<id<<",\"page\":"<<p
        <<",\"address\":"<<address(p)<<",\"accepted\":"<<(ok?"true":"false")
        <<",\"not_before\":"<<r.not_before.value<<"}\n";
    } else if(op=='A') {
      U until;in>>until;if(!in)throw std::runtime_error("bad advance");
      auto r=until?sim.advance_before(el::Tick{until}):sim.advance_until_yield();
      if(r.run.status!=el::RunStatus::Paused && r.run.status!=el::RunStatus::WaitingForInput)
        throw std::runtime_error("backend advance failed: "+r.run.explanation);
    } else if(op=='X') {
      if(!pending.empty())throw std::runtime_error("close before drain");
      sim.close_input();auto r=sim.run_to_completion();
      if(r.run.status!=el::RunStatus::Completed||!r.run.workload_success)throw std::runtime_error("not drained");
      std::cout<<"{\"type\":\"closed\",\"t\":"<<sim.now().value<<"}\n"<<std::flush;
      return 0;
    } else throw std::runtime_error("unknown command");
    std::cout<<"{\"type\":\"state\",\"t\":"<<sim.now().value<<",\"pending\":"<<pending.size()<<"}\n"<<std::flush;
  }
  throw std::runtime_error("EOF before explicit drain");
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;} }
