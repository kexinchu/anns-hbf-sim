// Conditional logical-page replay. Atomic trace order is not causal issue order.
// Compile/run only on authorized remote server; never a HBF E2E simulator.
#include <array>
#include <vector>
#include <fstream>
#include <iostream>
#include <string>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <limits>
using U=uint64_t;constexpr U invalid=~U(0),page=4096,grain=2097152;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct LRU {
 int slots;U banks;std::vector<std::array<U,4>> tags;std::vector<U> bankmiss;std::array<std::vector<U>,3> bankmiss_type;std::array<U,3> hits{},misses{};
 LRU(int s,U b):slots(s),banks(b),tags(b),bankmiss(b){for(auto&v:bankmiss_type)v.resize(b);clear();}
 void clear(){for(auto &t:tags)t.fill(invalid);}
 void access(U id,U bank,int type){auto &v=tags[bank];int pos=0;while(pos<slots&&v[pos]!=id)++pos;
  if(pos<slots)++hits[type];else{++misses[type];++bankmiss[bank];++bankmiss_type[type][bank];pos=slots-1;}
  for(int j=pos;j>0;--j)v[j]=v[j-1];v[0]=id;
 }
};
struct Rep {U bytes,stride,access;std::vector<uint8_t> resident;};
struct Event {uint32_t q,cta,round,type,node,reserved;};static_assert(sizeof(Event)==24);
int main(int argc,char**argv){try{
 if(argc==2&&std::string(argv[1])=="--self-test"){
  LRU one(1,1),two(2,1),four(4,1);for(U x:{0,1,0}){one.access(x,0,0);two.access(x,0,0);four.access(x,0,0);}need(one.misses[0]==3&&one.hits[0]==0,"one slot");need(two.misses[0]==2&&two.hits[0]==1,"two slots");two.clear();two.access(0,0,1);need(two.misses[1]==1,"cold reset");four.access(2,0,2);four.access(3,0,2);four.access(0,0,0);need(four.hits[0]==2,"four slots");std::cout<<"{\"passed\":true,\"tests\":[\"LRU1/2/4\",\"cold_reset\",\"shared_bank_namespace\"]}\n";return 0;
 }
 need(argc==3,"usage config output");std::ifstream cfg(argv[1]);need(bool(cfg),"config open");U banks,qlo,qhi,N;int reset;std::string mapping;cfg>>banks>>mapping>>reset>>qlo>>qhi>>N;need(banks>0&&(mapping=="modulo"||mapping=="xor_fold")&&(reset==0||reset==1)&&qlo<qhi,"config fields");
 std::array<Rep,3> reps;std::array<U,3> base{};U offset=0;for(int k=0;k<3;++k){std::string f;U count;cfg>>reps[k].bytes>>reps[k].stride>>reps[k].access>>count>>f;auto &r=reps[k];need(r.bytes>0&&r.access>0&&r.access<=r.stride&&r.access<=page,"rep fields");U gran=k==2?page:grain;r.resident.resize((r.bytes+gran-1)/gran);std::ifstream in(f,std::ios::binary);need(bool(in),"resident open");for(U i=0;i<count;++i){uint32_t id;in.read((char*)&id,4);need(bool(in)&&id<r.resident.size()&&!r.resident[id],"resident ID");r.resident[id]=1;}need(in.peek()==EOF,"resident trailing");base[k]=offset;offset+=(r.bytes+page-1)/page;}
 std::array<LRU,3> caches={LRU(1,banks),LRU(2,banks),LRU(4,banks)};std::array<U,3> resident_hits{},logical_pages{},compulsory{};std::vector<U> seen_external((offset+63)/64),bank_compulsory(banks);U events=0,batches=0,raw_refs=0;
 auto touch=[&](int type,U local){auto&r=reps[type];need(local<(r.bytes+page-1)/page,"page range");++logical_pages[type];U slot=type==2?local:local/(grain/page);if(r.resident[slot]){++resident_hits[type];return;}U phys=base[type]+local;U bank=(mapping=="modulo"?phys:(phys^(phys>>12)))%banks;U mask=U(1)<<(phys%64);if(!(seen_external[phys/64]&mask)){seen_external[phys/64]|=mask;++compulsory[type];++bank_compulsory[bank];}for(auto&cache:caches)cache.access(phys,bank,type);};
 U batch_count;cfg>>batch_count;std::vector<Event> buffer(65536);for(U bi=0;bi<batch_count;++bi){std::string eventfile,rawfile;U ne,nr,blo,bhi;cfg>>eventfile>>ne>>rawfile>>nr>>blo>>bhi;need(qlo<=blo&&blo<bhi&&bhi<=qhi,"batch query range");std::vector<bool> seen(bhi-blo,false);need(bool(cfg),"batch config");if(reset)for(auto&cache:caches)cache.clear();std::ifstream in(eventfile,std::ios::binary);need(bool(in),"events open");U left=ne;while(left){U take=std::min<U>(left,buffer.size());in.read((char*)buffer.data(),take*sizeof(Event));need(bool(in),"event truncated");for(U i=0;i<take;++i){auto&e=buffer[i];need(e.q>=blo&&e.q<bhi&&e.node<N&&e.reserved==0&&(e.type==1||e.type==2),"invalid event");seen[e.q-blo]=true;need(e.type!=1||e.round>=1,"graph round");int k=e.type==1?0:1;auto&r=reps[k];U start=U(e.node)*r.stride;need(start+r.access<=r.bytes,"row range");U first=start/page,last=(start+r.access-1)/page;touch(k,first);if(last!=first)touch(k,last);}left-=take;events+=take;}need(in.peek()==EOF,"event trailing");need(std::all_of(seen.begin(),seen.end(),[](bool x){return x;}),"missing query events");std::ifstream raw(rawfile,std::ios::binary);need(bool(raw),"raw open");for(U j=0;j<nr;++j){U id;raw.read((char*)&id,8);need(bool(raw),"raw truncated");touch(2,id);}need(raw.peek()==EOF,"raw trailing");raw_refs+=nr;++batches;}
 std::ofstream out(argv[2]);need(bool(out),"output open");out<<"{\"complete\":true,\"latency_valid\":false,\"banks\":"<<banks<<",\"mapping\":\""<<mapping<<"\",\"cold_reset_each_batch\":"<<(reset?"true":"false")<<",\"batches\":"<<batches<<",\"navigation_events\":"<<events<<",\"raw_page_references\":"<<raw_refs<<",\"compulsory_global_distinct_external_pages\":{\"graph\":"<<compulsory[0]<<",\"code\":"<<compulsory[1]<<",\"raw\":"<<compulsory[2]<<"},\"compulsory_global_max_bank_senses\":"<<*std::max_element(bank_compulsory.begin(),bank_compulsory.end())<<",\"compulsory_floor_scope\":\"initially cold, infinite retention across all batches; logical demands before unknown GPU L2 filtering\",\"variants\":[";
 for(int v=0;v<3;++v){if(v)out<<",";auto&c=caches[v];out<<"{\"slots_per_bank\":"<<c.slots<<",\"max_bank_senses\":"<<*std::max_element(c.bankmiss.begin(),c.bankmiss.end())<<",\"types\":{";for(int k=0;k<3;++k){if(k)out<<",";const char*name=k==0?"graph":k==1?"code":"raw";out<<"\""<<name<<"\":{\"logical_page_references\":"<<logical_pages[k]<<",\"resident_references\":"<<resident_hits[k]<<",\"bank_buffer_hits\":"<<c.hits[k]<<",\"bank_buffer_misses_senses\":"<<c.misses[k]<<",\"max_bank_senses_this_type\":"<<*std::max_element(c.bankmiss_type[k].begin(),c.bankmiss_type[k].end())<<"}";}out<<"}}";}out<<"],\"scope\":\"Conditional fixed atomic-log order; graph/code 4KiB logical page references, then actual chunk-dedup raw order. No causal issue/ready timing, GPU caches/coalescing, bank queues, transfer cost or E2E prediction.\"}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
