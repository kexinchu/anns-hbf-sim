#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif
using U=uint32_t; using Pair=std::pair<float,U>;
extern "C" void search_trace(const float* x,const U* graph,U n,U d,U degree,
 const float* queries,U nq,const U* perm,const U* inv,U cap,U L,U width,int extra,
 U* answers,double* stats,U* traces,U tracecap,int threads,const char* path){
 if(nq!=1)throw std::runtime_error("one query per trace");
 std::ofstream out;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(path,std::ios::binary);
 auto word=[&](U x){out.write((char*)&x,4);};
 auto vec=[&](const std::vector<U>& a){word(a.size());out.write((const char*)a.data(),a.size()*4);};
 word(0x50474132);word(n);word(d);word(degree);word(L);word(width);word(extra);
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(U qi=0;qi<nq;qi++){
  std::unordered_set<U> seen,expanded,loaded;
  seen.reserve(L*degree*4); expanded.reserve(L*4); loaded.reserve(L*degree*4);
  std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> frontier;
  std::priority_queue<Pair> best;
  std::vector<U> waveids,waveparents,wavenav;std::vector<float> wavescores;
  std::unordered_map<U,float> distances;
  uint64_t scored=0,extras=0,rounds=0,expansions=0,maxpages=0;
  auto compute=[&](U v){
   if(distances.count(v))return distances.at(v);
   float ip=0;const float* a=x+uint64_t(v)*d;const float* q=queries+uint64_t(qi)*d;
   for(U j=0;j<d;j++)ip+=a[j]*q[j];
   distances[v]=ip;waveids.push_back(v);wavescores.push_back(ip);++scored;return ip;
  };
  auto score=[&](U v,bool isextra){
   if(!seen.insert(v).second)return;
   float ip=compute(v);wavenav.push_back(v);Pair p{-ip,v};extras+=isextra;
   if(best.size()<L||p<best.top()){best.push(p);frontier.push(p);if(best.size()>L)best.pop();}
  };
  auto fetch=[&](std::vector<U> required){
   waveids.clear();wavescores.clear();wavenav.clear();
   std::sort(required.begin(),required.end());required.erase(std::unique(required.begin(),required.end()),required.end());
   std::vector<U> fresh;
   for(U v:required){U page=inv[v]/cap;if(loaded.insert(page).second)fresh.push_back(page);}
   if(!fresh.empty())++rounds;
   if(extra==2){auto pages=fresh;std::sort(pages.begin(),pages.end());for(U p:pages)for(U j=p*cap;j<std::min(n,(p+1)*cap);j++)compute(perm[j]);}
   // Every required page has now completed the abstract demand wave.
   for(U v:required)score(v,false);
   U demanded=wavenav.size();
   if(extra==1){std::sort(fresh.begin(),fresh.end());for(U p:fresh)for(U j=p*cap;j<std::min(n,(p+1)*cap);j++)score(perm[j],true);}
   maxpages=std::max(maxpages,uint64_t(loaded.size()));
   word(1);vec(waveparents);vec(required);vec(fresh);vec(waveids);word(demanded);out.write((char*)wavescores.data(),wavescores.size()*4);vec(wavenav);
  };
  std::vector<U> seeds;for(U k=0;k<4;k++)seeds.push_back(U(uint64_t(k)*n/4));fetch(seeds);
  while(!frontier.empty()){
   std::vector<U> parents;
   while(parents.size()<width&&!frontier.empty()){
    Pair p=frontier.top();
    if(best.size()==L&&p>best.top()){while(!frontier.empty())frontier.pop();break;}
    frontier.pop();if(!expanded.insert(p.second).second)continue;
    parents.push_back(p.second);
    if(traces&&expansions<tracecap)traces[uint64_t(qi)*tracecap+expansions]=p.second;
    ++expansions;
   }
   if(parents.empty())break;
   std::vector<U> need;
   for(U v:parents){ // record is in the read-once page cache before adjacency access
    if(!loaded.count(inv[v]/cap))__builtin_trap();
    for(U j=0;j<degree;j++){U w=graph[uint64_t(v)*degree+j];if(w<n&&!seen.count(w))need.push_back(w);}
   }
   waveparents=parents;fetch(need);
  }
  std::vector<Pair> sorted;while(!best.empty()){sorted.push_back(best.top());best.pop();}std::sort(sorted.begin(),sorted.end());
  for(U k=0;k<10;k++)answers[uint64_t(qi)*10+k]=k<sorted.size()?sorted[k].second:UINT32_MAX;
  double* s=stats+uint64_t(qi)*6;s[0]=loaded.size();s[1]=rounds;s[2]=scored;s[3]=extra==2?scored-seen.size():extras;s[4]=expansions;s[5]=maxpages*4096;
  word(0);out.write((char*)answers,40);out.write((char*)s,48);if(!out)throw std::runtime_error("trace write failed");
 }
}
