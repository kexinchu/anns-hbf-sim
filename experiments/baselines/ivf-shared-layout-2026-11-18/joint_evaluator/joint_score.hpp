// Original implementation for the shared evaluation control; no third-party code.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
namespace joint {
using U=uint32_t; using I=int64_t;
struct Score { I ticks=0,pages=0; bool operator==(const Score&o)const{return ticks==o.ticks&&pages==o.pages;} bool operator<(const Score&o)const{return ticks<o.ticks||(ticks==o.ticks&&pages<o.pages);} };
struct Move { int64_t x=-1,y=-1,a=-1,b=-1; }; // records x/y, logical pages a/b
struct Result { Score before,after; uint64_t affected=0; double seconds=0; };
class Evaluator {
public:
 std::vector<U> page,physical; // record->logical page, logical page->physical slot
 std::vector<std::vector<U>> members;
 std::vector<uint64_t> roff; std::vector<U> rquery; // immutable record->query CSR
 std::vector<std::vector<std::pair<U,U>>> counts; // sorted distinct logical page/count
 std::vector<std::array<int,256>> banks;
 std::vector<std::array<int,16>> channels;
 Score total; uint64_t evaluations=0,affected_queries=0; double evaluation_seconds=0;
 static I tick(const std::array<int,256>&b,const std::array<int,16>&c){return std::max(I(16320)* *std::max_element(b.begin(),b.end())+1024,I(16320)+1024* *std::max_element(c.begin(),c.end()));}
 Evaluator(std::vector<U> p,std::vector<U> ph,const std::vector<std::vector<U>>&queries,U capacity):page(std::move(p)),physical(std::move(ph)) {
  if(!capacity||physical.empty()||page.size()!=physical.size()*size_t(capacity))throw std::runtime_error("capacity");
  auto sorted=physical;std::sort(sorted.begin(),sorted.end());for(U i=0;i<sorted.size();++i)if(sorted[i]!=i)throw std::runtime_error("physical not permutation");
  members.resize(physical.size());for(U v=0;v<page.size();++v){if(page[v]>=physical.size())throw std::runtime_error("page range");members[page[v]].push_back(v);}for(auto&m:members)if(m.size()!=capacity)throw std::runtime_error("occupancy");
  roff.assign(page.size()+1,0);counts.resize(queries.size());banks.resize(queries.size());channels.resize(queries.size());
  for(U q=0;q<queries.size();++q){auto ids=queries[q];std::sort(ids.begin(),ids.end());if(std::adjacent_find(ids.begin(),ids.end())!=ids.end())throw std::runtime_error("duplicate query record");
   std::vector<U> ps;for(U v:ids){if(v>=page.size())throw std::runtime_error("record range");++roff[v+1];ps.push_back(page[v]);}std::sort(ps.begin(),ps.end());
   for(U p0:ps){auto&cs=counts[q];if(!cs.empty()&&cs.back().first==p0)++cs.back().second;else cs.emplace_back(p0,1);}
   banks[q].fill(0);channels[q].fill(0);for(auto pc:counts[q]){U b=physical[pc.first]%256;++banks[q][b];++channels[q][b%16];}
   total.pages+=counts[q].size();total.ticks+=counts[q].empty()?0:tick(banks[q],channels[q]);
  }
  std::partial_sum(roff.begin(),roff.end(),roff.begin());rquery.resize(roff.back());auto pos=roff;
  for(U q=0;q<queries.size();++q)for(U v:queries[q])rquery[pos[v]++]=q;
 }
 U count(U q,U p)const{const auto&cs=counts[q];auto it=std::lower_bound(cs.begin(),cs.end(),std::pair<U,U>{p,0});return it!=cs.end()&&it->first==p?it->second:0;}
 bool has(U v,U q)const{return std::binary_search(rquery.begin()+roff[v],rquery.begin()+roff[v+1],q);}
 void setcount(U q,U p,U n){auto&cs=counts[q];auto it=std::lower_bound(cs.begin(),cs.end(),std::pair<U,U>{p,0});if(it!=cs.end()&&it->first==p){if(n)it->second=n;else cs.erase(it);}else if(n)cs.insert(it,{p,n});}
 Result evaluate(Move m,bool commit=false){
  auto start=std::chrono::steady_clock::now();bool rs=m.x>=0,bs=m.a>=0;
  if(rs!=(m.y>=0)||bs!=(m.b>=0)||(!rs&&!bs))throw std::runtime_error("invalid move pair");
  if((rs&&(uint64_t(m.x)>=page.size()||uint64_t(m.y)>=page.size()))||(bs&&(uint64_t(m.a)>=physical.size()||uint64_t(m.b)>=physical.size())))throw std::runtime_error("move range");
  U px=rs?page[m.x]:0,py=rs?page[m.y]:0;std::vector<U> touched,qs;
  auto addrecord=[&](U v){qs.insert(qs.end(),rquery.begin()+roff[v],rquery.begin()+roff[v+1]);};
  if(rs){touched.push_back(px);touched.push_back(py);addrecord(m.x);addrecord(m.y);}
  if(bs){touched.push_back(m.a);touched.push_back(m.b);for(U v:members[m.a])addrecord(v);for(U v:members[m.b])addrecord(v);}
  std::sort(touched.begin(),touched.end());touched.erase(std::unique(touched.begin(),touched.end()),touched.end());std::sort(qs.begin(),qs.end());qs.erase(std::unique(qs.begin(),qs.end()),qs.end());
  auto newbank=[&](U p){return physical[bs&&p==m.a?m.b:bs&&p==m.b?m.a:p]%256;};
  Result out;out.before=total;out.after=total;out.affected=qs.size();
  for(U q:qs){auto bb=banks[q];auto cc=channels[q];I page_delta=0;std::vector<std::pair<U,U>> updates;
   int hx=rs?has(m.x,q):0,hy=rs?has(m.y,q):0;
   for(U p:touched){int old=count(q,p),n=old;if(rs){if(p==px)n+=hy-hx;if(p==py)n+=hx-hy;}if(n<0)throw std::runtime_error("negative count");U ob=physical[p]%256,nb=newbank(p);
    if(old){--bb[ob];--cc[ob%16];}if(n){++bb[nb];++cc[nb%16];}page_delta+=(n>0)-(old>0);updates.emplace_back(p,n);
   }
   I oldtick=counts[q].empty()?0:tick(banks[q],channels[q]);I newsize=I(counts[q].size())+page_delta;I nt=newsize?tick(bb,cc):0;
   out.after.ticks+=nt-oldtick;out.after.pages+=page_delta;
   if(commit){banks[q]=bb;channels[q]=cc;for(auto pc:updates)setcount(q,pc.first,pc.second);}
  }
  if(commit){if(rs&&px!=py){auto ix=std::find(members[px].begin(),members[px].end(),U(m.x));auto iy=std::find(members[py].begin(),members[py].end(),U(m.y));*ix=m.y;*iy=m.x;std::swap(page[m.x],page[m.y]);}if(bs)std::swap(physical[m.a],physical[m.b]);total=out.after;}
  out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();++evaluations;affected_queries+=out.affected;evaluation_seconds+=out.seconds;return out;
 }
};
}
