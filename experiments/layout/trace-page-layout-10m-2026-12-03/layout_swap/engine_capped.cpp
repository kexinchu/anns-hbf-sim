#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>
#include <unordered_set>
#include <cmath>
#include <fstream>
#include <iomanip>
#ifdef _OPENMP
#include <omp.h>
#endif
using U=uint32_t; using Pair=std::pair<float,U>;
extern "C" void search(const float* x,const U* graph,U n,U d,U degree,
 const float* queries,U nq,const U* perm,const U* inv,U cap,U L,U width,int extra,
 U* answers,double* stats,U* traces,U tracecap,int threads,const char* logfile,int64_t skip,int maxstep){
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(U qi=0;qi<nq;qi++){
  std::ofstream log; if(logfile)log.open(logfile); log<<std::setprecision(9); U step=0;
  std::unordered_set<U> seen,expanded,loaded;
  seen.reserve(L*degree*4); expanded.reserve(L*4); loaded.reserve(L*degree*4);
  std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> frontier;
  std::priority_queue<Pair> best;
  uint64_t scored=0,extras=0,rounds=0,expansions=0,maxpages=0;
  auto score=[&](U v,bool isextra){
   if(isextra&&(skip==-2||int64_t(v)==skip)){if(log)log<<"K "<<step<<" "<<v<<"\n";return;}
   if(!seen.insert(v).second)return;
   float ip=0;const float* a=x+uint64_t(v)*d;const float* q=queries+uint64_t(qi)*d;
   for(U j=0;j<d;j++)ip+=a[j]*q[j];
   Pair p{-ip,v};++scored;extras+=isextra;
   bool admitted=best.size()<L||p<best.top();
   if(log)log<<"S "<<step<<" "<<rounds<<" "<<v<<" "<<inv[v]/cap<<" "<<isextra<<" "<<admitted<<" "<<ip<<"\n";
   if(admitted){best.push(p);frontier.push(p);if(best.size()>L)best.pop();}
  };
  auto fetch=[&](std::vector<U> required){
   std::sort(required.begin(),required.end());required.erase(std::unique(required.begin(),required.end()),required.end());
   std::vector<U> fresh;
   for(U v:required){U page=inv[v]/cap;if(loaded.insert(page).second)fresh.push_back(page);}
   if(!fresh.empty())++rounds;
   if(log){for(U p:fresh)log<<"F "<<step<<" "<<rounds<<" "<<p<<"\n";for(U v:required)log<<"D "<<step<<" "<<v<<" "<<inv[v]/cap<<"\n";}
   // Every required page has now completed the abstract demand wave.
   for(U v:required)score(v,false);
   if(extra){std::sort(fresh.begin(),fresh.end());for(U p:fresh)for(U j=p*cap;j<std::min(n,(p+1)*cap);j++)score(perm[j],true);}
   maxpages=std::max(maxpages,uint64_t(loaded.size()));
  };
  std::vector<U> seeds;for(U k=0;k<4;k++)seeds.push_back(U(uint64_t(k)*n/4));fetch(seeds);
  while(!frontier.empty()){
   if(maxstep>=0 && int(step)>=maxstep){if(log)log<<"C "<<step<<" "<<rounds<<"\n";break;}
   ++step;
   std::vector<U> parents;
   while(parents.size()<width&&!frontier.empty()){
    Pair p=frontier.top();
    if(best.size()==L&&p>best.top()){while(!frontier.empty())frontier.pop();break;}
    frontier.pop();if(!expanded.insert(p.second).second)continue;
    parents.push_back(p.second);if(log)log<<"E "<<step<<" "<<rounds<<" "<<p.second<<"\n";
    if(traces&&expansions<tracecap)traces[uint64_t(qi)*tracecap+expansions]=p.second;
    ++expansions;
   }
   if(parents.empty())break;
   std::vector<U> need;
   for(U v:parents){ // record is in the read-once page cache before adjacency access
    if(!loaded.count(inv[v]/cap))__builtin_trap();
    for(U j=0;j<degree;j++){U w=graph[uint64_t(v)*degree+j];if(w<n&&!seen.count(w)){need.push_back(w);if(log)log<<"N "<<step<<" "<<v<<" "<<w<<"\n";}}
   }
   fetch(need);
  }
  std::vector<Pair> sorted;while(!best.empty()){sorted.push_back(best.top());best.pop();}std::sort(sorted.begin(),sorted.end());
  for(U k=0;k<10;k++)answers[uint64_t(qi)*10+k]=k<sorted.size()?sorted[k].second:UINT32_MAX;
  double* s=stats+uint64_t(qi)*6;s[0]=loaded.size();s[1]=rounds;s[2]=scored;s[3]=extras;s[4]=expansions;s[5]=maxpages*4096;
 }
}
extern "C" void pack(const U* graph,U n,U degree,U cap,const U* order,const uint64_t* off,
 const U* targets,U* perm,U* inv){
 std::vector<uint8_t> used(n);U pos=0;
 auto add=[&](U v){if(v<n&&!used[v]){used[v]=1;perm[pos]=v;inv[v]=pos;++pos;}};
 for(U i=0;i<n;i++){
  U v=order?order[i]:i;if(used[v])continue;
  U end=std::min(n,(pos/cap+1)*cap);add(v);
  if(off)for(uint64_t j=off[v];j<off[v+1]&&pos<end;j++)add(targets[j]);
  for(U j=0;j<degree&&pos<end;j++)add(graph[uint64_t(v)*degree+j]);
 }
 if(pos!=n)__builtin_trap();
}
