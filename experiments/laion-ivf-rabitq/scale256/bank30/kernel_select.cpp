#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
struct Event {uint32_t page,pid; float score; uint32_t epoch; uint64_t stamp;};
static_assert(sizeof(Event)==24);
struct Output {uint32_t page,wave; uint64_t ready;};
static int64_t now(){using namespace std::chrono;return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();}
struct Candidate {unsigned page;float score;int origin;};
struct Stage {uint64_t ready,done; uint32_t cap,pool,group,pad;};
struct Selector {
  Event* ring;
  bool use_bank;
  std::vector<Candidate> pool,rank;
  std::array<unsigned,32768> hash_keys,hash_values;
  std::array<bool,11000> sent;
  std::array<unsigned,20000> counts;
  std::array<int,4> credit_by_group;
  std::array<Stage,4> stages;
  std::vector<Output> emitted;
  std::atomic<int> epoch{0},finished{0},shutdown{0},published{0};
  std::thread worker;
  explicit Selector(Event* r,bool bank):ring(r),use_bank(bank) {
    pool.reserve(11000);rank.reserve(11000);emitted.reserve(2048);

    worker=std::thread([this]{loop();});
  }
  ~Selector(){shutdown.store(1);epoch.store(-1);epoch.notify_one();worker.join();}
  void aim(unsigned page, float score){
    if(!page)return;
    unsigned pos=(page*2654435761u)>>17;
    while(hash_keys[pos]!=0 && hash_keys[pos]!=page)pos=(pos+1)&32767;
    if(hash_keys[pos]==0){
      hash_keys[pos]=page;hash_values[pos]=pool.size();
      pool.push_back({page,score,int(pool.size())});counts[page%20000]++;
    }else{
      auto& c=pool[hash_values[pos]];c.score=std::min(c.score,score);
    }
  }
  void run(int active) {
    published.store(0,std::memory_order_release);pool.clear();hash_keys.fill(0);sent.fill(false);emitted.clear();counts.fill(0);
    credit_by_group.fill(0);
    int done=0;
    for(int wave=0;wave<4;++wave) {
      // A fixed group identifies its reservoir by a known range of 480 CTAs.
      // Use acquire loads on the doorbell. Independent groups may finish out of order.
      int g=-1;
      while(g<0 && !shutdown.load(std::memory_order_relaxed)){
        for(int i=0;i<4;i++){
          if(!(done&(1<<i)) && __atomic_load_n(&ring[9728+i].epoch,__ATOMIC_ACQUIRE)==unsigned(active)){
            g=i;break;
          }
        }
        if(g<0)_mm_pause();
      }
      if(g<0)return;
      done|=1<<g;
      auto begin=now();
      int credits=0;
      for(int i=0;i<2048;++i){
        auto& s=ring[i];
        if(__atomic_load_n(&s.epoch,__ATOMIC_ACQUIRE)==unsigned(active) && int(s.pid>>30)==g){
          aim(s.page,s.score);credits++;
        }
      }
      for(int i=0;i<1920;++i){
        Event& s=ring[2048+1920*g+i];
        aim(s.page,s.score);
      }
      credit_by_group[g]=credits;
      rank.clear();
      for(auto c:pool) {
        if(sent[c.origin])continue;
        unsigned depth=counts[c.page%20000];
        // The cold short-score pool is uncertain. Damp extra collision votes
        // rather than treating every visible candidate as an inevitable demand.
        if(use_bank) c.score-=0.04f*std::min(3u,depth-1);
        rank.push_back(c);
      }
      auto less=[](auto a,auto b){return a.score<b.score || (a.score==b.score && a.page<b.page);};
      if(size_t(credits)<rank.size())std::nth_element(rank.begin(),rank.begin()+credits,rank.end(),less);
      if(size_t(credits)>rank.size())std::abort();
      auto start=emitted.size();
      for(int j=0;j<credits;j++){sent[rank[j].origin]=true;emitted.push_back({rank[j].page,unsigned(g),0});}
      published.store(emitted.size(),std::memory_order_release);
      auto stop=now();
      for(size_t j=start;j<emitted.size();j++)emitted[j].ready=stop;
      stages[wave]={uint64_t(begin),uint64_t(stop),unsigned(credits),unsigned(pool.size()),unsigned(g),0};
    }
  }
  void loop(){
    cpu_set_t allowed;
    pthread_getaffinity_np(pthread_self(),sizeof(allowed),&allowed);
    std::vector<int> cpus;
    for(int i=0;i<CPU_SETSIZE;++i)if(CPU_ISSET(i,&allowed))cpus.push_back(i);
    if(cpus.size()>=4){
      cpu_set_t target;CPU_ZERO(&target);
      CPU_SET(cpus[cpus.size()-(use_bank?1:2)],&target);
      pthread_setaffinity_np(pthread_self(),sizeof(target),&target);
    }
    int prev=0;
    while(!shutdown.load(std::memory_order_relaxed)){
      int next=epoch.load(std::memory_order_acquire);
      if(next==prev){epoch.wait(prev,std::memory_order_relaxed);continue;}
      if(next<0)return;
      run(next);prev=next;finished.store(next,std::memory_order_release);
    }
  }
};
extern "C" Selector* bank_worker(Event* r,int bank){return new Selector(r,bank);}
extern "C" void bank_start(Selector* s,int epoch){s->epoch.store(epoch,std::memory_order_release);s->epoch.notify_one();}
extern "C" unsigned bank_finish(Selector* s,int epoch,Output* out,Stage* stats){
  while(s->finished.load(std::memory_order_acquire)!=epoch)_mm_pause();
  std::memcpy(out,s->emitted.data(),s->emitted.size()*sizeof(Output));
  std::memcpy(stats,s->stages.data(),4*sizeof(Stage));
  return s->emitted.size();
}
extern "C" void bank_destroy(Selector* s){delete s;}

extern "C" unsigned bank_issued(Selector* s){return s->published.load(std::memory_order_acquire);}
extern "C" const Output* bank_queue(Selector* s){return s->emitted.data();}
