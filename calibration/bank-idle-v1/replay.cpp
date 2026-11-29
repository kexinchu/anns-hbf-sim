#include "bank_adapter.hpp"
#include <queue>
#include <random>
#include <iostream>
int main(){using U=std::uint64_t;struct E{U t,id;std::function<void()> f;};auto cmp=[](const E&a,const E&b){return std::tie(a.t,a.id)>std::tie(b.t,b.id);};
std::priority_queue<E,std::vector<E>,decltype(cmp)> q(cmp);U now=0,id=0;std::mt19937 rng(314159);hbfsim::physical::hbm::HbmConfig cfg;cfg.capacity_bytes=1<<20;
BankAdapter m(cfg,64,[&](U t,std::function<void()> f){if(t<now)throw std::runtime_error("past");q.push({t,id++,f});},[&](U lane,U a,U b,U n){std::cout<<"burst "<<lane<<" "<<a<<" "<<b<<" "<<n<<"\n";});
for(unsigned i=0;i<100;++i){now+=rng()%1000000;U a=rng()%10000,n=1+rng()%512;bool wr=rng()%2;
if(!m.submit(now,wr,a,n,[&](U a,U b){std::cout<<"done "<<a<<" "<<b<<"\n";}))throw std::runtime_error("capacity");
while(!q.empty()){auto e=q.top();q.pop();now=e.t;e.f();}if(m.resident_bursts())throw std::runtime_error("leak");}}
