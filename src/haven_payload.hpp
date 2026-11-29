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
 const unsigned dim,element;const std::vector<std::vector<unsigned>> ids;
 private:
 std::vector<std::vector<unsigned>> requested_pages_;
 public:
 std::vector<unsigned char> backing;
 std::vector<double> query;
 std::vector<std::map<unsigned,std::array<unsigned char,4096>>> fetched;
 std::vector<std::vector<Score>> scores;
 std::vector<std::set<unsigned>> delivered;
 enum class Stage { Receiving, Computed, Selected, Released };
 std::vector<Stage> stage;
 void require(unsigned job,Stage expected)const{if(stage.at(job)!=expected)throw std::logic_error("invalid payload stage");}
 HavenPayload(unsigned d,unsigned e,std::vector<std::vector<unsigned>> input, std::vector<double> q={}, std::vector<unsigned char> data={}):dim(d),element(e),ids(std::move(input)),fetched(ids.size()),scores(ids.size()),delivered(ids.size()),stage(ids.size(),Stage::Receiving){
  if(!((dim==128&&element==1)||(dim==100&&element==1)||(dim==768&&element==4))||ids.empty()||ids.size()>32)throw std::invalid_argument("unsupported payload layout/jobs");
  for(auto& row:ids){if(row.empty()||row.size()>1024||std::set<unsigned>(row.begin(),row.end()).size()!=row.size())throw std::invalid_argument("invalid candidates");for(auto i:row)if(i>=1024)throw std::invalid_argument("candidate range");}
  // Immutable candidate descriptors: compute page coverage once, before any delivery.
  for(const auto& row:ids){std::set<unsigned> pages;
   for(unsigned i:row){const unsigned a=i*dim*element,b=a+dim*element;
    for(unsigned page=a/4096;page<=(b-1)/4096;++page)pages.insert(page);
   }
   requested_pages_.emplace_back(pages.begin(),pages.end());
  }
  if(q.empty()){for(unsigned x=0;x<dim;++x)q.push_back((17*7+x*3)%31);}
  if((q.size()!=dim&&q.size()!=ids.size()*dim)||!std::all_of(q.begin(),q.end(),[](double v){return std::isfinite(v);}))throw std::invalid_argument("invalid query");
  query=std::move(q);
  if(!data.empty()&&data.size()!=1024*dim*element)throw std::invalid_argument("invalid backing length");
  backing.resize(((1024*dim*element+4095)/4096)*4096);
  if(!data.empty()){std::copy(data.begin(),data.end(),backing.begin());return;}
  for(unsigned i=0;i<1024;++i)for(unsigned x=0;x<dim;++x){unsigned value=(i*7+x*3)%31;auto offset=(i*dim+x)*element;if(element==1)backing[offset]=value;else{float f=value;std::memcpy(backing.data()+offset,&f,4);}}
 }
 std::vector<std::vector<unsigned>> pages()const{return requested_pages_;}
 void deliver(unsigned job,unsigned page,bool corrupt=false){
  require(job,Stage::Receiving);
  const auto& expected=requested_pages_.at(job);if(!std::binary_search(expected.begin(),expected.end(),page))throw std::logic_error("unrequested payload page");
  if(delivered[job].count(page))throw std::logic_error("duplicate payload");
  std::array<unsigned char,4096> data{};unsigned source=corrupt?(page+1)%(backing.size()/4096):page;
  if((source+1)*4096>backing.size())throw std::logic_error("payload range");
  std::copy_n(backing.begin()+source*4096,4096,data.begin());fetched[job][page]=data;delivered[job].insert(page);
 }
 bool candidate_ready(unsigned job,unsigned candidate)const{
  require(job,Stage::Receiving);
  const auto& row=ids.at(job);
  if(std::find(row.begin(),row.end(),candidate)==row.end())throw std::logic_error("unknown candidate");
  unsigned a=candidate*dim*element,b=a+dim*element;
  for(unsigned page=a/4096;page<=(b-1)/4096;++page)if(!fetched.at(job).count(page))return false;
  return true;
 }
 double distance(unsigned job,unsigned i)const{
  double score=0;
  for(unsigned x=0;x<dim;++x){unsigned address=(i*dim+x)*element;unsigned char raw[4]{};
   for(unsigned b=0;b<element;++b)raw[b]=fetched.at(job).at((address+b)/4096).at((address+b)%4096);
   double value;if(element==1)value=raw[0];else{float f;std::memcpy(&f,raw,4);value=f;}
   double delta=value-query.at((query.size()==dim?0:job*dim)+x);double squared=delta*delta;score+=squared;
  }
  if(!std::isfinite(score))throw std::logic_error("nonfinite score");
  return score;
 }
 void compute_candidate(unsigned job,unsigned candidate){
  if(!candidate_ready(job,candidate))throw std::logic_error("candidate pages incomplete");
  for(auto [score,id]:scores.at(job))if(id==candidate)throw std::logic_error("duplicate candidate compute");
  const double score=distance(job,candidate); // Commit this candidate only after success.
  scores[job].push_back({score,candidate});
  if(scores[job].size()==ids[job].size())stage[job]=Stage::Computed;
 }
 std::vector<unsigned> retire_consumed_pages(unsigned job){
  const auto state=stage.at(job);
  if(state!=Stage::Receiving&&state!=Stage::Computed)throw std::logic_error("invalid page retirement stage");
  std::set<unsigned> completed;for(auto [score,id]:scores.at(job))completed.insert(id);
  std::vector<unsigned> retired;
  for(const auto& [page,data]:fetched.at(job)){
   bool needed=false;
   for(unsigned id:ids.at(job))if(!completed.count(id)){
    const unsigned a=id*dim*element,b=a+dim*element;
    if(a/4096<=page&&page<=(b-1)/4096){needed=true;break;}
   }
   if(!needed)retired.push_back(page);
  }
  for(unsigned page:retired)fetched[job].erase(page);
  return retired;
 }
 void compute(unsigned job){
  require(job,Stage::Receiving);
  if(!scores.at(job).empty())throw std::logic_error("mixed batch/stream compute");
  std::vector<Score> pending_scores;
  for(auto i:ids[job])pending_scores.push_back({distance(job,i),i});
  scores[job]=std::move(pending_scores);stage[job]=Stage::Computed;
 }
 unsigned passes(unsigned job)const{unsigned n=ids.at(job).size(),k=std::min(100u,n);return n<=256?1:1+(n-256+256-k-1)/(256-k);}
 struct SortWork {unsigned passes=0,layers=0,comparisons=0;};
 void select(unsigned job,SortWork* observed=nullptr){
  require(job,Stage::Computed);
  SortWork work_count;
  auto input=scores[job];std::vector<Score> kept;unsigned k=std::min<std::size_t>(100,input.size());std::size_t offset=0;
  while(offset<input.size()){++work_count.passes;auto work=kept;while(work.size()<256&&offset<input.size())work.push_back(input[offset++]);work.resize(256,{std::numeric_limits<double>::infinity(),std::numeric_limits<unsigned>::max()});
   for(unsigned block=2;block<=256;block*=2)for(unsigned stride=block/2;stride;stride/=2){++work_count.layers;for(unsigned i=0;i<256;++i){unsigned j=i^stride;if(j>i){++work_count.comparisons;if((work[i]>work[j])==((i&block)==0))std::swap(work[i],work[j]);}}}
   kept.assign(work.begin(),work.begin()+std::min<std::size_t>(k,offset));
  }scores[job]=std::move(kept);stage[job]=Stage::Selected;if(observed)*observed=work_count;
 }
 void release(unsigned job){require(job,Stage::Selected);fetched[job].clear();stage[job]=Stage::Released;}
 bool drained()const{for(auto s:stage)if(s!=Stage::Released)return false;for(auto&p:fetched)if(!p.empty())return false;return true;}
};
