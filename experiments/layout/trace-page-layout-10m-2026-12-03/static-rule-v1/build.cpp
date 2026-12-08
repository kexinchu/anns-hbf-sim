#include <vector>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cstdio>
using U=uint32_t;
extern "C" void build(const float*x,const U*g,U n,U dim,U deg,int mode,U*perm,U*inv,uint64_t*stats){
 std::vector<uint8_t> used(n);U pos=0,next=0;
 auto ip=[&](U a,U b){double s=0;for(U j=0;j<dim;j++)s+=double(x[uint64_t(a)*dim+j])*x[uint64_t(b)*dim+j];stats[9]++;return s;};
 auto add=[&](U v){used[v]=1;perm[pos]=v;inv[v]=pos++;};
 for(U a=0;a<n;a++){if(used[a])continue;stats[0]++;add(a);if(pos==n)break;
  std::vector<U> na;std::vector<std::pair<double,U>> avail;double tau=std::numeric_limits<double>::infinity();
  for(U j=0;j<deg;j++){U v=g[uint64_t(a)*deg+j];if(v>=n||v==a)continue;na.push_back(v);double s=ip(a,v);tau=std::min(tau,s);if(!used[v])avail.emplace_back(-s,v);}
  std::sort(avail.begin(),avail.end());avail.erase(std::unique(avail.begin(),avail.end()),avail.end());
  U b=n,d=n;if(!avail.empty()){b=avail[0].second;add(b);stats[1]++;if(avail.size()>1)d=avail[1].second;}
  if(pos<n&&pos%3&&b<n){
   U chosen=d; if(mode){
    std::vector<U> covered=na;for(U j=0;j<deg;j++){U v=g[uint64_t(b)*deg+j];if(v<n)covered.push_back(v);}covered.push_back(a);covered.push_back(b);std::sort(covered.begin(),covered.end());covered.erase(std::unique(covered.begin(),covered.end()),covered.end());
    auto gain=[&](U c){int count=0;std::vector<U> seen;for(U j=0;j<deg;j++){U w=g[uint64_t(c)*deg+j];if(w>=n||w==c||std::binary_search(covered.begin(),covered.end(),w)||std::find(seen.begin(),seen.end(),w)!=seen.end())continue;seen.push_back(w);if(ip(a,w)>=tau)count++;}return count;};
    int oldgain=d<n?gain(d):0,best=oldgain;double bestip=d<n?ip(a,d):-std::numeric_limits<double>::infinity();std::vector<U> candidates;
    for(U i=0;i<4;i++){U u=g[uint64_t(a)*deg+(i*deg/4)];if(u>=n)continue;for(U j=0;j<4;j++){U c=g[uint64_t(u)*deg+(j*deg/4)];if(c<n&&!used[c]&&c!=d)candidates.push_back(c);}}
    std::sort(candidates.begin(),candidates.end());candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());stats[2]+=candidates.size();
    for(U c:candidates){double s=ip(a,c);if(s<tau)continue;stats[3]++;int v=gain(c);if(v>oldgain&&(v>best||(v==best&&(s>bestip||(s==bestip&&c<chosen))))){chosen=c;best=v;bestip=s;}}
    if(chosen!=d){stats[4]++;stats[5]+=best-oldgain;stats[6]+=oldgain;stats[7]+=best;}
   }
   if(chosen<n)add(chosen);
  }
  while(pos<n&&pos%3){while(next<n&&used[next])next++;add(next);stats[8]++;}
  if(stats[0]%500000==0){fprintf(stderr,"BUILD mode%d pages%llu\n",mode,(unsigned long long)stats[0]);fflush(stderr);}
 }
}
