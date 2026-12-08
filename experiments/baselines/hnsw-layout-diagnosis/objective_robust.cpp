#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using U=uint32_t;
struct Use {U query,wave;};
struct Wave {U query,offset;std::vector<U> vectors;};
U read(std::ifstream& f){U x;f.read((char*)&x,4);if(!f)throw std::runtime_error("input");return x;}
int main(int argc,char** argv){
 if(argc!=4)throw std::runtime_error("objective_swap input output_prefix proposals");
 std::ifstream f(argv[1],std::ios::binary);
 U n=read(f),nq=read(f);
 std::vector<U> page(n);f.read((char*)page.data(),4*n);
 std::vector<std::array<U,8>> members(n/8);
 std::vector<U> fill(n/8,0),position(n);
 for(U v=0;v<n;v++){position[v]=fill[page[v]];members[page[v]][fill[page[v]]++]=v;}
 for(U x:fill)if(x!=8)throw std::runtime_error("capacity");
 std::vector<std::vector<Use>> uses(n);
 std::vector<Wave> waves;
 std::vector<std::vector<U>> queryvecs(nq);
 for(U q=0;q<nq;q++){
  U nw=read(f);
  for(U t=0;t<nw;t++){
   U len=read(f),wi=waves.size();
   Wave wave{q,(U)queryvecs[q].size(),{}};
   for(U k=0;k<len;k++){U v=read(f);wave.vectors.push_back(v);queryvecs[q].push_back(v);uses[v].push_back({q,wi});}
   waves.push_back(std::move(wave));
  }
 }
 using First=std::map<U,U>;
 auto first=[&](U p){
  First result;
  for(U v:members[p])for(auto a:uses[v]){
   auto it=result.find(a.query);
   if(it==result.end()||a.wave<it->second)result[a.query]=a.wave;
  }
  return result;
 };
 std::vector<First> earliest;
 std::vector<int> cold(waves.size(),0);
 long senses=0,paid=0;
 for(U p=0;p<members.size();p++){
  earliest.push_back(first(p));
  for(auto [q,w]:earliest.back()){++cold[w];++senses;}
 }
 for(int c:cold)paid+=c>0;
 const auto initial_cold=cold;
 std::mt19937 rng(20261115);
 U accepted=0,proposals=std::stoul(argv[3]);
 std::cout<<"initial "<<paid<<" "<<senses<<"\n";
 auto save=[&](U step){
  std::ofstream out(std::string(argv[2])+"_"+std::to_string(step)+".bin",std::ios::binary);
  out.write((char*)page.data(),4*n);
  std::cout<<step<<" "<<accepted<<" "<<paid<<" "<<senses<<std::endl;
 };
 save(0);
 for(U step=1;step<=proposals;step++){
  if(step%500000==0)save(step-1);
  U wi=rng()%waves.size();
  auto &wave=waves[wi];
  if(!wave.offset || wave.vectors.empty() || cold[wi]>4 || cold[wi]==0)continue;
  std::vector<U> targets;
  for(U v:wave.vectors)if(earliest[page[v]].at(wave.query)==wi)targets.push_back(v);
  if(targets.empty())continue;

  std::map<U,std::array<U,8>> originals;
  bool feasible=true;
  for(U v:targets){
   U a=page[v],b=a,w=v;
   bool found=false;
   for(int attempt=0;attempt<24 && !found;attempt++){
    U donor=queryvecs[wave.query][rng()%wave.offset];
    b=page[donor];
    if(a==b)continue;
    U minfreq=UINT32_MAX;
    for(U z:members[b]){
     bool early=false;
     for(auto use:uses[z])if(use.query==wave.query && use.wave<=wi){early=true;break;}
     if(!early && uses[z].size()<minfreq){w=z;minfreq=uses[z].size();found=true;}
    }
   }
   if(!found){feasible=false;break;}
   if(!originals.count(a))originals[a]=members[a];
   if(!originals.count(b))originals[b]=members[b];
   members[a][position[v]]=w;
   members[b][position[w]]=v;
   std::swap(page[v],page[w]);std::swap(position[v],position[w]);
  }
  std::map<U,int> change;
  std::map<U,First> replacement;
  if(feasible){
   for(auto &[p,old]:originals){
    replacement[p]=first(p);
    for(auto [q,t]:earliest[p])--change[t];
    for(auto [q,t]:replacement[p])++change[t];
   }
  }
  long dp=0,ds=0; std::array<long,2> fold{{0,0}};
  for(auto [t,delta]:change){long change_paid=(cold[t]+delta>0)-(cold[t]>0);dp+=change_paid;fold[waves[t].query%2]+=change_paid;ds+=delta;}
  if(feasible && fold[0]<=0 && fold[1]<=0 && (dp<0 || (dp==0 && ds<0))){
   for(auto &[p,now]:replacement)earliest[p]=std::move(now);
   for(auto [t,delta]:change)cold[t]+=delta;
   paid+=dp;senses+=ds;++accepted;
  } else {
   for(auto &[p,old]:originals){
    members[p]=old;
    for(U j=0;j<8;j++){page[old[j]]=p;position[old[j]]=j;}
   }
  }

 }
 save(proposals);
 // Independent recomputation checks incremental objective and single-copy membership.
 std::vector<int> check(waves.size(),0);long check_senses=0;
 std::vector<U> seen(n,0);
 for(U p=0;p<members.size();p++){
  for(U v:members[p]){if(page[v]!=p)throw std::runtime_error("mapping");++seen[v];}
  for(auto [q,t]:first(p)){++check[t];++check_senses;}
 }
 long check_paid=0;for(int x:check)check_paid+=x>0;
 if(check!=cold||check_paid!=paid||check_senses!=senses)throw std::runtime_error("objective");
 for(U x:seen)if(x!=1)throw std::runtime_error("duplicate");
 long repaired=0,broken=0;
 for(U t=0;t<cold.size();t++){repaired+=initial_cold[t]>0 && cold[t]==0;broken+=initial_cold[t]==0 && cold[t]>0;}
 std::cout<<"repaired "<<repaired<<" broken "<<broken<<std::endl;
}
