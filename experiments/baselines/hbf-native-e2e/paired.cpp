// Shared online producer + bounded SSD/exact-rerank consumers. No future-query batching.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <libaio.h>
#include <unistd.h>
#include <sys/resource.h>
#include <nvtx3/nvToolsExt.h>
using Clock=std::chrono::steady_clock;
static double now(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
static void until(double t){if(now()<t)std::this_thread::sleep_until(Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(t))));}
static uint64_t proc_reads(){std::ifstream f("/proc/self/io");std::string k;uint64_t v;while(f>>k>>v)if(k=="read_bytes:")return v;return 0;}
static void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
struct Query {double arrival=0,admit=0,nav_end=0,io_begin=0,finish=0,batch_ms=0,io_ms=0,exact_ms=0;uint64_t steps=0,scores=0;int reads=0,hits=0,batch=0;std::vector<int64_t> candidates;};
struct Cache {
 struct Node {size_t slot;std::list<int64_t>::iterator it;};size_t slots,next=0;char* slab=nullptr;std::list<int64_t> lru;std::unordered_map<int64_t,Node> map;std::mutex mu;
 Cache(size_t bytes):slots(bytes/4096){if(slots){require(posix_memalign((void**)&slab,4096,slots*4096)==0,"cache allocation failed");memset(slab,0,slots*4096);map.reserve(slots);}}
 ~Cache(){free(slab);}
 bool get(int64_t page,char* dst){if(!slots)return false;std::lock_guard<std::mutex> g(mu);auto i=map.find(page);if(i==map.end())return false;memcpy(dst,slab+i->second.slot*4096,4096);lru.splice(lru.begin(),lru,i->second.it);return true;}
 void put(int64_t page,const char* src){if(!slots)return;std::lock_guard<std::mutex> g(mu);auto i=map.find(page);if(i!=map.end()){lru.splice(lru.begin(),lru,i->second.it);return;}size_t slot;if(next<slots)slot=next++;else{int64_t old=lru.back();slot=map.at(old).slot;map.erase(old);lru.pop_back();}memcpy(slab+slot*4096,src,4096);lru.push_front(page);map.emplace(page,Node{slot,lru.begin()});}
};
template<class T>T symbol(void* lib,const char* name){void* p=dlsym(lib,name);require(p!=nullptr,name);return reinterpret_cast<T>(p);}
int main(int argc,char**argv){try{
 // kind lib index adjacency query exact R B workers max_pending rate max_batch_delay_ms probes mode EF cache_MiB output_prefix
 require(argc==19,"args: kind lib index adjacency query exact R B workers pending rate delay_ms probes mode EF cache_MiB output_prefix mock_ids");
 const std::string kind=argv[1],out=argv[17];int R=atoi(argv[7]),B=atoi(argv[8]),T=atoi(argv[9]),pending_cap=atoi(argv[10]),probes=atoi(argv[13]),mode=atoi(argv[14]),ef=atoi(argv[15]);size_t cachebytes=strtoull(argv[16],nullptr,10)*1024*1024;double rate=atof(argv[11]),delay=atof(argv[12])/1000;
 require(R>=10&&R<=512&&B>=1&&B<=512&&T>=1&&T<=8&&pending_cap>=B&&rate>=0&&delay>=0,"invalid pipeline configuration");
 std::ifstream f(argv[5],std::ios::binary);uint32_t nq,dim;f.read((char*)&nq,4);f.read((char*)&dim,4);require(f.good()&&nq>0&&dim==512,"bad queries");std::vector<float> queries((size_t)nq*dim);f.read((char*)queries.data(),queries.size()*4);require(f.good(),"short query file");
 int fd=open(argv[6],O_RDONLY|O_DIRECT);require(fd>=0,"O_DIRECT exact file open failed");
 void *lib=nullptr,*handle=nullptr;int64_t maxid=2000000;size_t used=0,total=0;std::vector<int64_t> mock;
 using Error=const char*(*)();Error error=nullptr;using GOpen=void*(*)(const char*,const char*,int,int,int);using GSearch=int(*)(void*,const float*,int,int64_t*,uint64_t*,uint64_t*);GSearch gsearch=nullptr;
 using IOpen=void*(*)(const char*,const char*,int,int,int);using ISearch=int(*)(void*,const float*,int,int,int,int,int64_t*,float*);ISearch isearch=nullptr;
 using Memory=int(*)(size_t*,size_t*);Memory memory=nullptr;using Stats=int(*)(size_t*,size_t*,size_t*,size_t*);Stats stats=nullptr;using Close=void(*)(void*);Close close_search=nullptr;
 size_t device_cap=0;
 if(kind=="mock"){
  std::ifstream mf(argv[18],std::ios::binary);uint32_t q,r;mf.read((char*)&q,4);mf.read((char*)&r,4);require(mf.good()&&q==nq&&r>=uint32_t(R),"mock shape");std::vector<int32_t> tmp((size_t)q*r);mf.read((char*)tmp.data(),tmp.size()*4);require(mf.good(),"short mock ids");mock.resize((size_t)nq*R);for(size_t i=0;i<nq;i++)for(int j=0;j<R;j++)mock[i*R+j]=tmp[i*r+j];
 }else{
  lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);require(lib!=nullptr,dlerror()?"dlopen failed; inspect dynamic dependencies":"dlopen failed");
  if(kind=="graph"){
   error=symbol<Error>(lib,"resident_error");handle=symbol<GOpen>(lib,"resident_open")(argv[3],argv[4],ef,R,B);gsearch=symbol<GSearch>(lib,"resident_search");memory=symbol<Memory>(lib,"resident_memory");close_search=symbol<Close>(lib,"resident_close");
  }else{
   require(kind=="pq"||kind=="rabitq","unknown kind");error=symbol<Error>(lib,"cuvs_error");memory=symbol<Memory>(lib,"cuvs_memory");require(memory(&used,&total)==0,"context");device_cap=used+3ull*1024*1024*1024;require(total>=device_cap+384ull*1024*1024,"free GPU memory");require(symbol<int(*)(size_t)>(lib,"cuvs_budget_begin")(device_cap)==0,"RMM budget setup failed");handle=symbol<IOpen>(lib,"cuvs_open")(kind.c_str(),argv[3],dim,B,R);isearch=symbol<ISearch>(lib,"cuvs_search");memory=symbol<Memory>(lib,"cuvs_memory");stats=symbol<Stats>(lib,"cuvs_rmm_stats");close_search=symbol<Close>(lib,"cuvs_close");
  }
  if(!handle)throw std::runtime_error(error());require(memory(&used,&total)==0&&used<=device_cap,"prelaunch GPU memory budget");
 }
 Cache cache(cachebytes);std::vector<Query> rows(nq);std::vector<int32_t> answers((size_t)nq*10);std::deque<int> ready;std::mutex mu,trace_mu;std::condition_variable cv;bool stopped=false;std::exception_ptr worker_error;int pending=0;std::atomic<uint64_t> readseq{0};
 std::ofstream trace;if(getenv("GPU_PROFILE_IO_TRACE")){trace.open(getenv("GPU_PROFILE_IO_TRACE"));trace<<"seq,qid,page,enqueue_ns,submit_ns,complete_ns,worker\n";}
 // Allocate/prefault all worker I/O and candidate state before the measured search.
 struct Worker {io_context_t io=0;char* pages=nullptr;std::vector<iocb> cbs;std::vector<io_event> events;std::vector<int64_t> pages_id;std::vector<int> missing;std::vector<double> enq,sub,complete;std::vector<uint64_t> seq;std::vector<std::pair<double,int>> exact;};
 std::vector<Worker> workers(T);for(auto&w:workers){require(io_setup(std::min({128,R,std::max(1,256/T)}),&w.io)==0,"io_setup failed");require(posix_memalign((void**)&w.pages,4096,(size_t)R*4096)==0,"worker allocation failed");memset(w.pages,0,(size_t)R*4096);w.cbs.resize(R);w.events.resize(std::min({128,R,std::max(1,256/T)}));w.pages_id.reserve(R);w.missing.reserve(R);w.enq.resize(R);w.sub.resize(R);w.complete.resize(R);w.seq.resize(R);w.exact.reserve(R);}
 std::vector<std::thread> threads;double t0=0;
 for(int ti=0;ti<T;ti++)threads.emplace_back([&,ti]{try{
  auto&w=workers[ti];for(;;){int qi;{std::unique_lock<std::mutex> lk(mu);cv.wait(lk,[&]{return stopped||!ready.empty();});if(ready.empty()){if(stopped)break;else continue;}qi=ready.front();ready.pop_front();}
   Query&q=rows[qi];q.io_begin=now();w.pages_id.clear();for(auto id:q.candidates){require(id>=0&&id<maxid,"invalid candidate ID");w.pages_id.push_back(id/2);}std::sort(w.pages_id.begin(),w.pages_id.end());w.pages_id.erase(std::unique(w.pages_id.begin(),w.pages_id.end()),w.pages_id.end());w.missing.clear();
   for(size_t i=0;i<w.pages_id.size();i++){if(cache.get(w.pages_id[i],w.pages+i*4096))++q.hits;else{w.missing.push_back(i);w.enq[i]=now();}}
   int sent=0,done=0,active=0;
   while(done<int(w.missing.size())){
    while(sent<int(w.missing.size())&&active<std::min({128,R,std::max(1,256/T)})){
     int i=w.missing[sent++];auto& cb=w.cbs[i];io_prep_pread(&cb,fd,w.pages+(size_t)i*4096,4096,w.pages_id[i]*4096);cb.data=(void*)(uintptr_t)i;w.seq[i]=readseq.fetch_add(1);w.sub[i]=now();iocb* ptr=&cb;require(io_submit(w.io,1,&ptr)==1,"io_submit failed");++active;
    }
    int n=io_getevents(w.io,1,active,w.events.data(),nullptr);require(n>0,"io_getevents failed");double completed=now();for(int j=0;j<n;j++){auto&e=w.events[j];require(e.res==4096&&e.res2==0,"bad I/O completion");int i=(uintptr_t)e.data;w.complete[i]=completed;cache.put(w.pages_id[i],w.pages+(size_t)i*4096);}done+=n;active-=n;
   }
   q.reads=w.missing.size();if(trace.is_open()){std::lock_guard<std::mutex> lk(trace_mu);for(int i:w.missing)trace<<w.seq[i]<<','<<qi<<','<<w.pages_id[i]<<','<<(uint64_t)(w.enq[i]*1e9)<<','<<(uint64_t)(w.sub[i]*1e9)<<','<<(uint64_t)(w.complete[i]*1e9)<<','<<ti<<'\n';}
   double te=now();q.io_ms=(te-q.io_begin)*1000;w.exact.clear();for(auto id:q.candidates){size_t i=std::lower_bound(w.pages_id.begin(),w.pages_id.end(),id/2)-w.pages_id.begin();const float*x=(float*)(w.pages+i*4096)+(id%2)*dim;double d=0;for(unsigned j=0;j<dim;j++){double z=double(x[j])-queries[(size_t)qi*dim+j];d+=z*z;}w.exact.emplace_back(d,id);}
   std::sort(w.exact.begin(),w.exact.end());for(int j=0;j<10;j++)answers[qi*10+j]=w.exact[j].second;q.finish=now();q.exact_ms=(q.finish-te)*1000;
   {std::lock_guard<std::mutex> lk(mu);--pending;}cv.notify_all();
  }
 }catch(...){std::lock_guard<std::mutex> lk(mu);worker_error=std::current_exception();stopped=true;cv.notify_all();}});
 rusage ru0,ru1;getrusage(RUSAGE_SELF,&ru0);uint64_t rb0=proc_reads();
 if(const char*ack=getenv("GPU_PROFILE_ACK")){if(const char*p=getenv("GPU_PROFILE_PHASE")){std::ofstream ph(p);ph<<"ready "<<getpid()<<std::endl;}while(access(ack,F_OK))usleep(1000);}
 std::vector<int64_t> ids((size_t)B*R);std::vector<float> distances((size_t)B*R);std::vector<uint64_t> steps(B),scores(B);size_t max_used=used,rmm_peak=0;std::exception_ptr producer_error;
 std::vector<double> schedule(nq);
 std::ifstream arrivals(argv[18]);
 for(auto& t:schedule) require(bool(arrivals>>t),"arrival trace");
 require(rate>0 && schedule.front()==0 && schedule.back()>0 && std::is_sorted(schedule.begin(),schedule.end()),"invalid schedule");
 const double scale=(nq-1)/(rate*schedule.back());for(auto& t:schedule)t*=scale;
 if(isearch(handle,queries.data(),B,R,probes,mode,ids.data(),distances.data()))throw std::runtime_error(error());
 nvtxRangePush("SearchKernel");t0=now();
 try{for(unsigned first=0;first<nq;){
  double arr=t0+schedule[first];until(arr);
  {std::unique_lock<std::mutex> lk(mu);cv.wait(lk,[&]{return stopped||pending<pending_cap;});if(worker_error)std::rethrow_exception(worker_error);}
  if(delay>0)until(std::min(arr+delay,t0+schedule[std::min<unsigned>(nq-1,first+B-1)]));
  int n=std::min<int>(B,std::upper_bound(schedule.begin()+first,schedule.end(),now()-t0)-(schedule.begin()+first));
  n=std::max(1,n);
  {std::lock_guard<std::mutex> lk(mu);n=std::min(n,pending_cap-pending);pending+=n;}
  double admit=now();for(int j=0;j<n;j++){rows[first+j].arrival=t0+schedule[first+j];rows[first+j].admit=admit;rows[first+j].batch=n;}
  if(kind=="mock")std::copy_n(mock.data()+(size_t)first*R,(size_t)n*R,ids.data());
  else if(kind=="graph"){if(gsearch(handle,queries.data()+(size_t)first*dim,n,ids.data(),steps.data(),scores.data()))throw std::runtime_error(error());}
  else if(isearch(handle,queries.data()+(size_t)first*dim,n,R,probes,mode,ids.data(),distances.data()))throw std::runtime_error(error());
  double ended=now();if(memory){require(memory(&used,&total)==0,"device memory query failed");max_used=std::max(max_used,used);require(used<=device_cap,"dynamic GPU memory budget exceeded");}if(stats){size_t current,peak,baseline,limit;require(stats(&current,&peak,&baseline,&limit)==0,"RMM stats failed");rmm_peak=std::max(rmm_peak,peak);}
  {std::lock_guard<std::mutex> lk(mu);for(int j=0;j<n;j++){auto&q=rows[first+j];q.nav_end=ended;q.batch_ms=(ended-admit)*1000;q.steps=steps[j];q.scores=scores[j];q.candidates.assign(ids.data()+(size_t)j*R,ids.data()+(size_t)(j+1)*R);std::vector<int64_t> check=q.candidates;std::sort(check.begin(),check.end());require(std::adjacent_find(check.begin(),check.end())==check.end(),"duplicate candidate IDs");if(R==10){
    std::vector<std::pair<float,int64_t>> ranked;
    for(int k=0;k<R;++k)ranked.emplace_back(distances[j*R+k],ids[j*R+k]);
    std::sort(ranked.begin(),ranked.end());
    for(int k=0;k<10;++k)answers[(first+j)*10+k]=ranked[k].second;
    q.io_begin=q.nav_end;q.finish=now();--pending;
   }else ready.push_back(first+j);}}
  cv.notify_all();first+=n;
 }}catch(...){producer_error=std::current_exception();}
 {std::unique_lock<std::mutex> lk(mu);if(!producer_error)cv.wait(lk,[&]{return worker_error||pending==0;});stopped=true;}cv.notify_all();for(auto&t:threads)t.join();
 double t1=now();nvtxRangePop();if(const char*p=getenv("GPU_PROFILE_PHASE")){std::ofstream ph(p);ph<<"done "<<getpid()<<std::endl;}
 if(producer_error)std::rethrow_exception(producer_error);if(worker_error)std::rethrow_exception(worker_error);
 getrusage(RUSAGE_SELF,&ru1);uint64_t rb1=proc_reads();
 std::ofstream csv(out+"-queries.csv");csv<<"qid,arrival_s,admission_s,completion_s,response_ms,admission_wait_ms,nav_batch_ms,consumer_queue_ms,io_ms,exact_ms,reads,cache_hits,batch_size,nav_steps,pq_scores\n";csv.precision(17);std::vector<double>lat;uint64_t reads=0,hits=0;
 for(unsigned i=0;i<nq;i++){auto&q=rows[i];lat.push_back((q.finish-q.arrival)*1000);reads+=q.reads;hits+=q.hits;csv<<i<<','<<q.arrival<<','<<q.admit<<','<<q.finish<<','<<lat.back()<<','<<(q.admit-q.arrival)*1000<<','<<q.batch_ms<<','<<(q.io_begin-q.nav_end)*1000<<','<<q.io_ms<<','<<q.exact_ms<<','<<q.reads<<','<<q.hits<<','<<q.batch<<','<<q.steps<<','<<q.scores<<'\n';}
 std::ofstream output(out+"_ids.bin",std::ios::binary);uint32_t k=10;output.write((char*)&nq,4);output.write((char*)&k,4);output.write((char*)answers.data(),answers.size()*4);output.close();
 std::sort(lat.begin(),lat.end());auto sec=[](timeval t){return t.tv_sec+t.tv_usec*1e-6;};
 fprintf(stderr,"GPU_PIPELINE_STATE hbm_used_bytes=%zu rmm_dynamic_peak_bytes=%zu cache_payload_bytes=%zu max_pending=%d max_batch=%d io_workers=%d\n",max_used,rmm_peak,cachebytes,pending_cap,B,T);
 printf("GPU_SCAN_RESULT queries=%u R=%d workers=%d wall_s=%.9f qps=%.6f p99_ms=%.6f host_bytes=%lu reads=%lu cache_hits=%lu cpu_user_s=%.9f cpu_sys_s=%.9f\n",nq,R,T,t1-t0,nq/(t1-t0),lat[std::min<size_t>(nq-1,ceil(.99*(nq-1)))],rb1-rb0,reads,hits,sec(ru1.ru_utime)-sec(ru0.ru_utime),sec(ru1.ru_stime)-sec(ru0.ru_stime));
 require(std::llabs(int64_t(rb1-rb0)-int64_t(reads*4096))<=4096||getenv("GPU_ALLOW_PROFILER_READS"),"process/explicit I/O mismatch");
 for(auto&w:workers){io_destroy(w.io);free(w.pages);}close(fd);if(close_search)close_search(handle);if(lib)dlclose(lib);return 0;
 }catch(std::exception const&e){fprintf(stderr,"PIPELINE_ERROR %s\n",e.what());return 2;}}
