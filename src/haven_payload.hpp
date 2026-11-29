#pragma once
#include <vector>
#include <map>
#include <set>
#include <array>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
// Real-byte sidecar: protocol carries symbolic tokens, not these bytes.
struct HavenPayload {
 using Score=std::pair<double,unsigned>;
 unsigned dim,element;std::vector<std::vector<unsigned>> ids;
 std::vector<unsigned char> backing;
 std::vector<std::map<unsigned,std::array<unsigned char,4096>>> fetched;
 std::vector<std::vector<Score>> scores;
 HavenPayload(unsigned d,unsigned e,std::vector<std::vector<unsigned>> input):dim(d),element(e),ids(std::move(input)),fetched(ids.size()),scores(ids.size()){
  backing.resize(((1024*dim*element+4095)/4096)*4096);
  for(unsigned i=0;i<1024;++i)for(unsigned x=0;x<dim;++x){unsigned value=(i*7+x*3)%31;auto offset=(i*dim+x)*element;if(element==1)backing[offset]=value;else{float f=value;std::memcpy(backing.data()+offset,&f,4);}}
 }
 std::vector<std::vector<unsigned>> pages()const{
  std::vector<std::vector<unsigned>> all;
  for(auto& row:ids){if(std::set<unsigned>(row.begin(),row.end()).size()!=row.size())throw std::invalid_argument("duplicate candidate");std::set<unsigned> p;
   for(auto i:row){if(i>=1024)throw std::invalid_argument("candidate range");auto a=i*dim*element,b=a+dim*element;for(unsigned page=a/4096;page<=(b-1)/4096;++page)p.insert(page);}
   all.emplace_back(p.begin(),p.end());
  }return all;
 }
 void deliver(unsigned job,unsigned page,bool corrupt=false){
  if(fetched[job].count(page))throw std::logic_error("duplicate payload");
  std::array<unsigned char,4096> data{};unsigned source=corrupt?(page+1)%(backing.size()/4096):page;
  if((source+1)*4096>backing.size())throw std::logic_error("payload range");
  std::copy_n(backing.begin()+source*4096,4096,data.begin());fetched[job][page]=data;
 }
 void compute(unsigned job){
  if(!scores[job].empty())throw std::logic_error("double compute");
  for(auto i:ids[job]){double score=0;
   for(unsigned x=0;x<dim;++x){unsigned address=(i*dim+x)*element;unsigned char raw[4]{};
    for(unsigned b=0;b<element;++b)raw[b]=fetched[job].at((address+b)/4096).at((address+b)%4096);
    double value;if(element==1)value=raw[0];else{float f;std::memcpy(&f,raw,4);value=f;}
    double delta=value-((17*7+x*3)%31);score+=delta*delta;
   }if(!std::isfinite(score))throw std::logic_error("nonfinite score");scores[job].push_back({score,i});
  }
 }
 unsigned passes(unsigned job)const{unsigned n=ids.at(job).size(),k=std::min(100u,n);return n<=256?1:1+(n-256+256-k-1)/(256-k);}
 void select(unsigned job){
  auto input=std::move(scores[job]);std::vector<Score> kept;unsigned k=std::min<std::size_t>(100,input.size());std::size_t offset=0;
  while(offset<input.size()){auto work=kept;while(work.size()<256&&offset<input.size())work.push_back(input[offset++]);work.resize(256,{std::numeric_limits<double>::infinity(),std::numeric_limits<unsigned>::max()});
   for(unsigned block=2;block<=256;block*=2)for(unsigned stride=block/2;stride;stride/=2)for(unsigned i=0;i<256;++i){unsigned j=i^stride;if(j>i&&((work[i]>work[j])==((i&block)==0)))std::swap(work[i],work[j]);}
   kept.assign(work.begin(),work.begin()+std::min<std::size_t>(k,offset));
  }scores[job]=std::move(kept);
 }
 void release(unsigned job){fetched[job].clear();}
 bool drained()const{for(auto&p:fetched)if(!p.empty())return false;return true;}
};
