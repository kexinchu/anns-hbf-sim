// Exercise the real SG3 refresh state machine with an independent Core stub.
#include "sg3_refresh.hpp"
#include <iostream>
#include <cassert>
#include <sstream>
using namespace sg3;
namespace fs=std::filesystem;
constexpr U target=2040*256+7;
const std::string good="1\n1 7 522247\n";
void plan(fs::path path, const std::string& suffix, bool alias=false){
  std::ofstream f(path);
  for(int i=1;i<=32;i++)f<<i<<' '<<(alias&&i==1?"-18446744073709551615":"0")<<" 0\n";
  f<<suffix;
}
bool rejects(fs::path path, const std::string& s,bool alias=false){
  plan(path,s,alias);
  EventQueue q;
  try{Refresh r("batch8",path,q,2000000);return false;}
  catch(std::invalid_argument const&){return true;}
}
int main(int argc,char** argv){
  assert(argc==2);
  fs::path out=argv[1];
  fs::create_directory(out);
  U invalid=0;
  for(auto& s:{"0\n","1\n0 7 522247\n","1\n1 7 522248\n","1\n1 7 522503\n","1\n1 7 524295\n",
      "1\n1 7 2055\n","1\n1 36871 522247\n","1\n1 7 522247\n0\n",
      "2\n1 7 522247\n2 71 522311\n","2\n1 7 522247\n2 2055 520199\n"}) {
    bool r=rejects(out/("neg"+std::to_string(++invalid)),s);
    std::cout<<"negative "<<invalid<<" rejected="<<r<<std::endl;assert(r);
  }
  bool r=rejects(out/"unsigned_alias",good,true);
  std::cout<<"negative charge alias rejected="<<r<<std::endl;assert(r);
  plan(out/"good",good);
  EventQueue q;
  Refresh x("batch8",out/"good",q,2000000);
  unsigned transfers=0;
  U available=0;
  x.bind([&](BankKey b){
      assert(b.channel==7&&b.die==0&&b.bank==(transfers%8)*4);
      ++transfers;available=std::max(q.now().value,available)+32000;
      return Tick{available+2000};
    },[](unsigned ch){assert(ch==7);},out);
  std::vector<gpu_ftl::PageCommand> stream;
  for(U i=0;i<2048;++i)stream.push_back(gpu_ftl::encode(i*256+7,i,1));
  auto bad=stream;bad[0]=gpu_ftl::encode(9375000,0,1);
  bool blocked=false;
  try{x.snapshot(bad,0,1,1,0);}catch(std::invalid_argument const&){blocked=true;}
  std::cout<<"outside image rejected="<<blocked<<std::endl;assert(blocked);
  x.snapshot(stream,0,2048,1,0);
  x.handoff(7);
  x.launch(1,3000);
  q.run_next();
  assert(q.now().value==1000&&x.stopped(7)&&!x.stopped(23)&&!transfers);
  blocked=false;
  try{x.handoff(7);}catch(std::invalid_argument const&){blocked=true;}
  assert(blocked);
  q.schedule_at(Tick{9000},EventPhase::Completion,[&]{x.delivered(7);});
  q.run();
  assert(!x.stopped(7)&&transfers==4096);
  const U expected=9000+256ull*(2000000+2*(8*32000+2000)+100000+100000000);
  assert(q.now().value==expected);
  auto fresh=stream;
  x.snapshot(fresh,0,2048,2,expected*3);
  for(U i=0;i<2048;++i){
    assert(stream[i].page()==i*256+7);
    assert(fresh[i].page()==2040ull*65536+stream[i].page());
    x.acknowledge(stream[i].page(),fresh[i].page(),expected*3);
  }
  for(U i=1;i<2048;++i)x.acknowledge(stream[i].page(),stream[i].page(),expected*3);
  q.run();
  assert(q.now().value==expected);
  x.acknowledge(7,7,3*expected+7);
  q.run();
  assert(q.now().value==expected+3+1000000000);
  x.drain();
  std::ostringstream report;x.stats(report,expected*3);
  std::cout<<"Passed early handoff guard, full remap, active old readers and deferred erase. "<<report.str()<<"\n";
}
