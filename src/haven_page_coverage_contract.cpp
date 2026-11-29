#include "haven_payload.hpp"
#include <random>
#include <iostream>
#include <type_traits>
static_assert(std::is_const_v<decltype(HavenPayload::ids)>);
static_assert(std::is_const_v<decltype(HavenPayload::dim)>);
static_assert(std::is_const_v<decltype(HavenPayload::element)>);
void check(bool ok){if(!ok)throw std::logic_error("coverage reference mismatch");}
int main(){
 std::mt19937 rng(20261130);unsigned cases=0,negative=0;
 for(auto layout:std::vector<std::pair<unsigned,unsigned>>{{100,1},{128,1},{768,4}}){
  for(unsigned trial=0;trial<12;++trial){
   std::vector<std::vector<unsigned>> jobs;
   for(unsigned j=0;j<(trial==11?32:1);++j){std::set<unsigned> ids{0,1,40,41,1023};
    while(ids.size()<(trial==10?1024:trial==0?5:64))ids.insert(rng()%1024);
    jobs.emplace_back(ids.begin(),ids.end());std::shuffle(jobs.back().begin(),jobs.back().end(),rng);
   }
   HavenPayload p(layout.first,layout.second,jobs);auto actual=p.pages();
   for(unsigned j=0;j<jobs.size();++j){
    // Independent byte enumeration, rather than production's interval endpoints.
    std::set<unsigned> pages;
    for(unsigned id:jobs[j])for(unsigned byte=0;byte<layout.first*layout.second;++byte)
     pages.insert((id*layout.first*layout.second+byte)/4096);
    check(actual[j]==std::vector<unsigned>(pages.begin(),pages.end()));
    auto copy=p.pages();copy[j].clear();check(p.pages()==actual);
    for(unsigned page:pages)p.deliver(j,page);
    check(p.fetched[j].size()==pages.size());
    for(int fault=0;fault<2;++fault){bool rejected=false;
     unsigned unrequested=0;while(pages.count(unrequested))++unrequested;
     try{p.deliver(j,fault?unrequested:*pages.begin());}catch(const std::logic_error&){rejected=true;}
     check(rejected);++negative;
    }
    p.compute(j);p.select(j);p.release(j);
   }
   check(p.drained());++cases;
  }
 }
 std::cout<<"PASS: "<<cases<<" coverage fixtures, "<<negative<<" duplicate/unrequested-page rejections\n";
}
