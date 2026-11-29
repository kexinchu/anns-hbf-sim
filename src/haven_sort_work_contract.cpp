#include "haven_payload.hpp"
#include <numeric>
#include <random>
#include <iostream>
void check(bool v){if(!v)throw std::logic_error("sort work mismatch");}
int main(){
 std::mt19937 rng(20261201);unsigned cases=0;
 for(unsigned n=1;n<=1024;++n){
  std::vector<unsigned> ids(n);std::iota(ids.begin(),ids.end(),0);
  for(unsigned pattern=0;pattern<4;++pattern){
   HavenPayload p(100,1,{ids});std::vector<HavenPayload::Score> input;
   for(unsigned id:ids)input.push_back({pattern==0?double(id):pattern==1?double(n-id):pattern==2?0.0:double(rng()%37),id});
   std::shuffle(input.begin(),input.end(),rng);
   // Direct sorter boundary fixture, not a media/compute execution.
   p.scores[0]=input;p.stage[0]=HavenPayload::Stage::Computed;
   auto reference=input;unsigned k=std::min(n,100u);
   if(k<n)std::nth_element(reference.begin(),reference.begin()+k,reference.end());
   reference.resize(k);std::sort(reference.begin(),reference.end());
   // Independent queue packing, no closed-form ceiling expression.
   unsigned left=n,kept=0,passes=0;
   while(left){unsigned take=std::min(left,256-kept);left-=take;kept=std::min(100u,kept+take);++passes;}
   HavenPayload::SortWork actual;p.select(0,&actual);
   check(p.scores[0]==reference);check(p.passes(0)==passes);
   check(actual.passes==passes&&actual.layers==passes*36&&actual.comparisons==passes*4608);
   ++cases;
  }
 }
 std::cout<<"PASS: "<<cases<<" exact top100 and independent pass/layer/comparator checks; no timing calibration\n";
}
