// Remote-only deterministic infrastructure smoke, never a fitting policy.
#include "joint_score.hpp"
#include <fstream>
#include <iostream>
#include <random>
#include <sys/resource.h>
#include <unistd.h>
#include <string>
using namespace joint;
void require(bool x,const char*s){if(!x)throw std::runtime_error(s);}
std::vector<U> read(const std::string&p,size_t n){std::ifstream f(p,std::ios::binary);require(bool(f),"input missing");std::vector<U>x(n);f.read((char*)x.data(),n*4);require(size_t(f.gcount())==n*4,"input length");require(f.peek()==EOF,"trailing bytes");return x;}
Score independent(const Evaluator&e,const std::vector<std::vector<U>>&qs){
 Score s;std::vector<U>occ(e.physical.size(),0);for(U p:e.page){require(p<occ.size(),"page range");++occ[p];}for(U n:occ)require(n==5,"occupancy");
 auto ph=e.physical;std::sort(ph.begin(),ph.end());for(U p=0;p<ph.size();++p)require(ph[p]==p,"permutation");
 for(U q=0;q<qs.size();++q){std::vector<U>p;for(U v:qs[q])p.push_back(e.page[v]);std::sort(p.begin(),p.end());std::vector<std::pair<U,U>>cs;for(U v:p){if(cs.empty()||cs.back().first!=v)cs.emplace_back(v,1);else ++cs.back().second;}
  require(cs==e.counts[q],"count state");std::array<int,256>b{};std::array<int,16>c{};for(auto t:cs){U bank=e.physical[t.first]%256;++b[bank];++c[bank%16];}require(b==e.banks[q]&&c==e.channels[q],"bank state");
  int mb=0,mc=0;for(int v:b)mb=std::max(mb,v);for(int v:c)mc=std::max(mc,v);s.pages+=cs.size();if(!cs.empty())s.ticks+=std::max(int64_t(16320)*mb+1024,int64_t(16320)+1024*mc);
 }
 require(s==e.total,"full score parity");return s;
}
int main(int argc,char**argv){
 char host[256];gethostname(host,255);require(std::string(host).rfind("cloudsys01",0)==0,"remote host only");require(argc==3,"map and query paths required");
 auto start=std::chrono::steady_clock::now();auto p=read(argv[1],10000000),flat=read(argv[2],33554432);std::vector<U>ph(2000000);std::iota(ph.begin(),ph.end(),0);std::vector<std::vector<U>>qs(32768);for(size_t q=0;q<qs.size();++q)qs[q].assign(flat.begin()+q*1024,flat.begin()+(q+1)*1024);flat.clear();flat.shrink_to_fit();auto original=p;
 auto init=std::chrono::steady_clock::now();Evaluator e(std::move(p),std::move(ph),qs,5);double initsec=std::chrono::duration<double>(std::chrono::steady_clock::now()-init).count();
 require(e.roff.size()==10000001&&e.roff[0]==0&&e.roff.back()==33554432&&e.rquery.size()==33554432,"CSR shape");
 for(U v=0;v<10000000;++v){require(e.roff[v]<=e.roff[v+1],"CSR monotone");for(uint64_t j=e.roff[v];j<e.roff[v+1];++j){require(e.rquery[j]<32768,"query range");if(j>e.roff[v])require(e.rquery[j-1]<e.rquery[j],"CSR unique sorted");}}
 for(U q=0;q<qs.size();++q)for(U v:qs[q])require(e.has(v,q),"forward reverse mismatch");
 auto initial=independent(e,qs);std::cout<<"INITIALIZED "<<initsec<<" "<<initial.ticks<<" "<<initial.pages<<std::endl;
 std::mt19937_64 rng(3819);uint64_t trialaffected=0,commitaffected=0;double trialseconds=0,commitseconds=0;unsigned fullchecks=1;
 for(unsigned i=0;i<1000;++i){Move m; // Predetermined workload, independent of score.
  m.x=rng()%10000000;m.y=rng()%10000000;m.a=rng()%2000000;m.b=rng()%2000000;
  auto r=e.evaluate(m,false);trialaffected+=r.affected;trialseconds+=r.seconds;require(e.total==initial,"trial mutated total");
  if(i==0||i==333||i==999){auto c=e.evaluate(m,true);commitaffected+=c.affected;commitseconds+=c.seconds;require(c.after==r.after,"trial commit parity");independent(e,qs);++fullchecks;auto u=e.evaluate(m,true);commitaffected+=u.affected;commitseconds+=u.seconds;independent(e,qs);++fullchecks;require(e.page==original,"inverse page map");for(U j=0;j<e.physical.size();++j)require(e.physical[j]==j,"inverse physical");require(e.total==initial,"inverse total");}
 }
 independent(e,qs);++fullchecks;require(e.page==original,"final original map");require(e.evaluations==1006,"evaluation accounting");struct rusage ru;getrusage(RUSAGE_SELF,&ru);
 std::cout<<"{\"complete\":true,\"seed\":3819,\"trial_proposals\":1000,\"evaluations\":"<<e.evaluations<<",\"affected_queries\":"<<e.affected_queries<<",\"trial_affected_queries\":"<<trialaffected<<",\"commit_inverse_affected_queries\":"<<commitaffected<<",\"trial_evaluation_seconds\":"<<trialseconds<<",\"commit_inverse_seconds\":"<<commitseconds<<",\"initialization_seconds\":"<<initsec<<",\"evaluation_seconds\":"<<e.evaluation_seconds<<",\"wall_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<",\"peak_RSS_KiB\":"<<ru.ru_maxrss<<",\"initial_score_ticks\":"<<initial.ticks<<",\"initial_page_incidences\":"<<initial.pages<<",\"full_recompute_checks\":"<<fullchecks<<",\"CSR_forward_reverse_pass\":true,\"final_original_map_restored\":true,\"optimized_layout_saved\":false}"<<std::endl;
}
