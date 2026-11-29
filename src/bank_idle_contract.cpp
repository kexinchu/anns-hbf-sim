#include "bank_hbm.hpp"
#include "bank_adapter.hpp"
#include <iostream>
#include <queue>
#include <random>
using U=std::uint64_t;
void require(bool x){if(!x)throw std::runtime_error("idle differential mismatch");}
void equal(const std::vector<BankHbm::Event>& a,const std::vector<BankHbm::Event>& b){
 require(a.size()==b.size());for(unsigned i=0;i<a.size();++i)
 require(std::tie(a[i].tick,a[i].id,a[i].bank,a[i].row,a[i].op)==std::tie(b[i].tick,b[i].id,b[i].bank,b[i].row,b[i].op));
}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}require(caught);}
int main(){try{
 std::mt19937 gen(271828);U events=0;
 for(unsigned seed=0;seed<200;++seed){
  BankHbm slow(4,16),fast(4,16);U t=0,id=0;
  rejects([&]{fast.advance_idle(10);});
  for(unsigned round=0;round<8;++round){
   for(unsigned n=0;n<8;++n){U bank=gen()%4,row=gen()%3;bool wr=gen()%2;
    require(slow.submit(t,++id,bank,row,wr));require(fast.submit(t,id,bank,row,wr));}
   rejects([&]{fast.advance_idle(t+100);});
   do{auto a=slow.step(t),b=fast.step(t);equal(a,b);events+=a.size();++t;}while(slow.resident());
   require(!fast.resident());rejects([&]{fast.advance_idle(t-1);});
   U next=t+(gen()%2000);
   while(t<next){require(slow.step(t++).empty());}
   fast.advance_idle(next);
  }
 }
 // A one-second idle interval is one billion synthetic 1ns cycles. Exercise
 // adapter restart without spending one billion host-side steps.
 struct E{U t,id;std::function<void()> f;};auto cmp=[](const E&a,const E&b){return std::tie(a.t,a.id)>std::tie(b.t,b.id);};
 std::priority_queue<E,std::vector<E>,decltype(cmp)> q(cmp);U now=0,seq=0,done=0,physical=0;
 hbfsim::physical::hbm::HbmConfig c;c.capacity_bytes=1<<20;
 BankAdapter adapter(c,16,[&](U t,std::function<void()> f){require(t>=now);q.push({t,seq++,std::move(f)});},[&](U,U s,U e,U b){require(s==now&&e>s);physical+=b;});
 auto drain=[&]{while(!q.empty()){auto e=q.top();q.pop();now=e.t;e.f();}};
 auto complete=[&](U a,U e){require(e==now&&e>a);++done;};
 require(adapter.submit(now,false,0,64,complete));drain();
 now+=1000000000003ULL;
 require(adapter.submit(now,true,4096,128,complete));drain();
 require(done==2&&physical==192&&!adapter.resident_bursts());
 std::cout<<"PASS 1600 idle transitions, "<<events<<" exact command/completion events; 3400 negative checks; long-idle adapter closure\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
