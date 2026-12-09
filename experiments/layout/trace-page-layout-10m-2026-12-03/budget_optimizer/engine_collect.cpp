#include <algorithm>
#include <cstdint>
#include <queue>
#include <vector>
#include <unordered_set>
#include <cmath>
#include <unordered_map>
#include <tuple>
#ifdef _OPENMP
#include <omp.h>
#endif
using U=uint32_t; using Pair=std::pair<float,U>;
extern "C" void collect(const float* x,const U* graph,U n,U d,U degree,
 const float* queries,U nq,const U* perm,const U* inv,U cap,U L,U width,int extra,
 U* answers,double* stats,U* traces,U tracecap,int threads,U* pageout,U pagecap,U* propout,U propcap){
 #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
 for(U qi=0;qi<nq;qi++){
  U step=0;bool propose=propout&&propcap;
  std::unordered_map<U,U> born,cause,anchor;std::unordered_map<U,float> ips;std::vector<std::pair<U,U>> expanded_order;std::vector<U> perstep(1,0);
  std::unordered_set<U> seen,expanded,loaded;
  seen.reserve(L*degree*4); expanded.reserve(L*4); loaded.reserve(L*degree*4);
  std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> frontier;
  std::priority_queue<Pair> best;
  uint64_t scored=0,extras=0,rounds=0,expansions=0,maxpages=0;
  auto score=[&](U v,bool isextra){
   if(!seen.insert(v).second)return;
   float ip=0;const float* a=x+uint64_t(v)*d;const float* q=queries+uint64_t(qi)*d;
   for(U j=0;j<d;j++)ip+=a[j]*q[j];
   Pair p{-ip,v};++scored;extras+=isextra;
   if(propose){born[v]=step;ips[v]=ip;if(isextra){U a=anchor[inv[v]/cap];auto it=cause.find(a);if(it!=cause.end())cause.emplace(v,it->second);}}
   if(best.size()<L||p<best.top()){best.push(p);frontier.push(p);if(best.size()>L)best.pop();}
  };
  auto fetch=[&](std::vector<U> required){
   std::sort(required.begin(),required.end());required.erase(std::unique(required.begin(),required.end()),required.end());
   std::vector<U> fresh;
   for(U v:required){U page=inv[v]/cap;if(loaded.insert(page).second){fresh.push_back(page);if(propose)anchor[page]=v;}}
   if(!fresh.empty())++rounds;
   // Every required page has now completed the abstract demand wave.
   for(U v:required)score(v,false);
   if(extra){std::sort(fresh.begin(),fresh.end());for(U p:fresh)for(U j=p*cap;j<std::min(n,(p+1)*cap);j++)score(perm[j],true);}
   maxpages=std::max(maxpages,uint64_t(loaded.size()));
  };
  std::vector<U> seeds;for(U k=0;k<4;k++)seeds.push_back(U(uint64_t(k)*n/4));fetch(seeds);
  while(!frontier.empty()){
   ++step;perstep.push_back(0);
   std::vector<U> parents;
   while(parents.size()<width&&!frontier.empty()){
    Pair p=frontier.top();
    if(best.size()==L&&p>best.top()){while(!frontier.empty())frontier.pop();break;}
    frontier.pop();if(!expanded.insert(p.second).second)continue;
    parents.push_back(p.second);++perstep[step];if(propose)expanded_order.emplace_back(p.second,step);
    if(traces&&expansions<tracecap)traces[uint64_t(qi)*tracecap+expansions]=p.second;
    ++expansions;
   }
   if(parents.empty())break;
   std::vector<U> need;
   for(U v:parents){ // record is in the read-once page cache before adjacency access
    if(!loaded.count(inv[v]/cap))__builtin_trap();
    for(U j=0;j<degree;j++){U w=graph[uint64_t(v)*degree+j];if(w<n&&!seen.count(w)){need.push_back(w);if(propose)cause.emplace(w,v);}}
   }
   fetch(need);
  }
  std::vector<Pair> sorted;while(!best.empty()){sorted.push_back(best.top());best.pop();}std::sort(sorted.begin(),sorted.end());
  for(U k=0;k<10;k++)answers[uint64_t(qi)*10+k]=k<sorted.size()?sorted[k].second:UINT32_MAX;
  if(pageout){std::vector<U> pp(loaded.begin(),loaded.end());std::sort(pp.begin(),pp.end());for(U j=0;j<std::min(U(pp.size()),pagecap);j++)pageout[uint64_t(qi)*pagecap+j]=pp[j];}
  if(propose){
   // tuple: sparse-window priority, separation, canonical swap pair.
   std::vector<std::tuple<int,int,U,U>> options;
   for(auto ev:expanded_order){U v=ev.first;U vs=born[v];if(vs<5)continue;U a=v;
    for(U depth=0;depth<10;depth++){auto it=cause.find(a);if(it==cause.end())break;a=it->second;auto bt=born.find(a);if(bt==born.end())break;U as=bt->second;if(as>=vs)break;U gap=vs-as;if(gap>8)break;if(gap<3||as<2)continue;
     U page=inv[a]/cap;if(page==inv[v]/cap)continue;U victim=UINT32_MAX;
     for(U j=page*cap;j<std::min(n,(page+1)*cap);j++){U u=perm[j];if(u==a||u==v)continue;
      if(victim==UINT32_MAX||std::make_tuple(expanded.count(u),ips[u],u)<std::make_tuple(expanded.count(victim),ips[victim],victim))victim=u;
     }
     if(victim==UINT32_MAX)continue;int sparse=0;for(U k=as+1;k<=vs&&k<perstep.size();k++)sparse+=perstep[k]<width;
     options.emplace_back(-sparse,-int(gap),std::min(v,victim),std::max(v,victim));
    }
   }
   std::sort(options.begin(),options.end());std::unordered_set<uint64_t> used;U count=0;
   for(auto op:options){U a=std::get<2>(op),b=std::get<3>(op);uint64_t key=uint64_t(a)*n+b;if(!used.insert(key).second)continue;U* z=propout+(uint64_t(qi)*propcap+count)*4;z[0]=a;z[1]=b;z[2]=-std::get<1>(op);z[3]=-std::get<0>(op);if(++count==propcap)break;}
  }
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

extern "C" void reverse_index(const U* pages,const uint64_t* qo,U nq,const uint64_t* po,U* out,U np){std::vector<uint64_t> cur(po,po+np);for(U q=0;q<nq;q++)for(uint64_t j=qo[q];j<qo[q+1];j++)out[cur[pages[j]]++]=q;}
