#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sys/resource.h>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>
#include "raw_uring.hpp"

// All public record fields are uint64_t: identical C/ctypes layout, no padding.
extern "C" {
struct IoStats {
  uint64_t pages, hits, extents, read_bytes, start_ns, done_ns, error;
  uint64_t events_written, cache_entries, cache_capacity;
};
struct IoEvent {
  uint64_t enqueue_ns, start_ns, read_begin_ns, read_end_ns, copy_end_ns;
  uint64_t disk, first_page, length_pages, requested_pages, worker;
};
struct IoTelemetry {
 uint64_t version,backend,worker_budget,actual_threads,inflight_limit,buffer_bytes;
 uint64_t build_wall_ns,build_cpu_ns,submit_wall_ns,submit_cpu_ns,credit_wait_wall_ns,credit_wait_cpu_ns;
 uint64_t drain_wait_wall_ns,drain_wait_cpu_ns,caller_cpu_ns,details_written;
};
struct IoResources {
 uint64_t version,backend,registered_files,registered_buffers,registered_buffer_bytes;
 uint64_t ring_mapping_bytes,ring_mapping_page_bytes,sq_entries,cq_entries;
 uint64_t setup_wall_ns,register_wall_ns,memlock_soft,memlock_hard,buffer_bytes,kernel_extra_bytes,reserved;
};
struct IoDetail {
 uint64_t eligible_ns,admitted_ns,queue_depth_at_admit,read_cpu_ns,read_syscall_wall_ns,read_syscall_calls;
 uint64_t copy_cpu_ns,copy_wall_ns,cache_put_cpu_ns,cache_put_wall_ns,submit_cpu_share_ns,reap_cpu_share_ns;
 uint64_t completion_observed_ns,submit_batch_size,backend,buffer_slot;
};
}
static_assert(sizeof(IoStats)==80 && sizeof(IoEvent)==80, "ABI layout");
static_assert(sizeof(IoTelemetry)==128 && sizeof(IoDetail)==128,"extended ABI layout");
namespace {
constexpr uint64_t PAGE=4096, FILE_BIT=1ull<<38, PAGE_MASK=FILE_BIT-1;
uint64_t now_ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t); return uint64_t(t.tv_sec)*1000000000ull+t.tv_nsec; }
uint64_t cpu_ns() { timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return uint64_t(t.tv_sec)*1000000000ull+t.tv_nsec; }
struct Slot { uint64_t key=0; int32_t previous=-1,next=-1; bool valid=false; };

// Fixed allocations: payload, slots, open-addressed hash. No allocating LRU nodes.
// At most 4096+64 bytes/entry, excluding the fixed Context object itself.
struct Cache {
  std::mutex mu;
  size_t capacity=0, size=0, tombstones=0;
  std::vector<uint8_t> payload;
  std::vector<Slot> slots;
  std::vector<int32_t> table;
  int32_t head=-1,tail=-1;
  void initialize(uint64_t budget) {
    capacity=budget/(PAGE+64);
    if(capacity>size_t(std::numeric_limits<int32_t>::max()/4)) throw std::invalid_argument("cache too large");
    if(!capacity)return;
    size_t ht=1; while(ht<capacity*2) ht*=2;
    uint64_t actual=capacity*(PAGE+sizeof(Slot))+ht*sizeof(int32_t);
    if(actual>budget)throw std::logic_error("cache capacity accounting");
    payload.resize(capacity*PAGE);slots.resize(capacity);table.assign(ht,-1);
  }
  size_t hash(uint64_t k)const { k^=k>>30;k*=0xbf58476d1ce4e5b9ull;k^=k>>27;k*=0x94d049bb133111ebull;k^=k>>31;return size_t(k)&(table.size()-1); }
  size_t find(uint64_t key)const {
    size_t p=hash(key);
    for(size_t n=0;n<table.size();++n,p=(p+1)&(table.size()-1)) {
      int32_t s=table[p];if(s==-1)return table.size();
      if(s>=0 && slots[s].key==key)return p;
    }return table.size();
  }
  void insert_hash(int32_t s) {
    size_t p=hash(slots[s].key);
    for(size_t n=0;n<table.size();++n,p=(p+1)&(table.size()-1))if(table[p]<0){if(table[p]==-2)--tombstones;table[p]=s;return;}
    std::abort(); // capacity load <= 1/2, so no legal state can reach this.
  }
  void rebuild() {std::fill(table.begin(),table.end(),-1);tombstones=0;for(size_t i=0;i<size;++i)insert_hash(int32_t(i));}
  void unlink(int32_t s) {
    auto &v=slots[s];if(v.previous>=0)slots[v.previous].next=v.next;else head=v.next;
    if(v.next>=0)slots[v.next].previous=v.previous;else tail=v.previous;
  }
  void front(int32_t s) {
    auto &v=slots[s];v.previous=-1;v.next=head;if(head>=0)slots[head].previous=s;else tail=s;head=s;
  }
  bool get(uint64_t key,uint8_t*out) {
    if(!capacity)return false;std::lock_guard<std::mutex>lock(mu);
    size_t p=find(key);if(p==table.size())return false;int32_t s=table[p];
    std::memcpy(out,payload.data()+size_t(s)*PAGE,PAGE);unlink(s);front(s);return true;
  }
  void put(uint64_t key,const uint8_t*data) {
    if(!capacity)return;std::lock_guard<std::mutex>lock(mu);
    size_t p=find(key);int32_t s;
    if(p!=table.size()){s=table[p];unlink(s);}
    else if(size<capacity){s=int32_t(size++);slots[s].valid=true;slots[s].key=key;insert_hash(s);}
    else {s=tail;unlink(s);p=find(slots[s].key);table[p]=-2;++tombstones;slots[s].key=key;insert_hash(s);}
    std::memcpy(payload.data()+size_t(s)*PAGE,data,PAGE);front(s);
    if(tombstones>table.size()/4)rebuild();
  }
  size_t entries(){std::lock_guard<std::mutex>lock(mu);return size;}
};
struct Batch {
  std::mutex mu;std::condition_variable cv;size_t remaining=0;
  std::atomic<uint64_t> bytes{0},error{0};
  void fail(uint64_t e){uint64_t zero=0;error.compare_exchange_strong(zero,e?e:EIO);}
  void finish(){std::lock_guard<std::mutex>lock(mu);if(!--remaining)cv.notify_one();}
};
struct Requested { size_t output_index; uint64_t key; };
struct Job {
  std::shared_ptr<Batch> batch;uint8_t*out=nullptr;IoEvent*event=nullptr;
  IoDetail*detail=nullptr;IoDetail data{};bool profile=false;
  uint64_t enqueue=0,disk=0,first=0,length=0;
  std::vector<Requested> pages;
};
struct Context {
  int fds[2]={-1,-1};Cache cache;bool stop=false;int backend=0,worker_budget=0,actual_threads=0,inflight=0;
  std::mutex mu;std::condition_variable cv[2],space;
  std::deque<Job> jobs[2];size_t queue_limit[2]={0,0};int disk_depth[2]={0,0};
  std::vector<std::thread> threads;std::vector<uint8_t*>buffers;
  std::unique_ptr<RawUring>rings[2];IoResources resources{};
  ~Context(){
    {std::lock_guard<std::mutex>lock(mu);stop=true;}cv[0].notify_all();cv[1].notify_all();space.notify_all();
    for(auto&t:threads)if(t.joinable())t.join();
    for(auto&r:rings)r.reset(); // Drain above; unregister and destroy rings before freeing payload.
    for(auto*p:buffers)std::free(p);
    for(int fd:fds)if(fd>=0)::close(fd);
  }
  void initialize(const char*p0,const char*p1,int workers,uint64_t budget,int kind,int limit){
    if(!p0||!p1||workers<1||workers>128||kind<0||kind>4||limit<1||limit>128||limit>workers||(kind&&limit<2))throw std::invalid_argument("invalid io_create arguments");
    backend=kind;worker_budget=workers;inflight=limit;actual_threads=backend>=2?2:limit;
    resources.version=1;resources.backend=backend;resources.buffer_bytes=uint64_t(limit)*PAGE*256;resources.kernel_extra_bytes=UINT64_MAX;
    rlimit lim{};if(getrlimit(RLIMIT_MEMLOCK,&lim)==0){resources.memlock_soft=lim.rlim_cur;resources.memlock_hard=lim.rlim_max;}
    uint64_t setup_start=now_ns();
    fds[0]=::open(p0,O_RDONLY|O_DIRECT|O_CLOEXEC);if(fds[0]<0)throw std::runtime_error("open file 0");
    fds[1]=::open(p1,O_RDONLY|O_DIRECT|O_CLOEXEC);if(fds[1]<0)throw std::runtime_error("open file 1");
    cache.initialize(budget);disk_depth[0]=(limit+1)/2;disk_depth[1]=limit/2;
    queue_limit[0]=(backend?disk_depth[0]:limit)*4;queue_limit[1]=backend?disk_depth[1]*4:0;
    for(int i=0;i<limit;++i){void*p=nullptr;int e=posix_memalign(&p,PAGE,PAGE*256);if(e){errno=e;throw std::bad_alloc();}buffers.push_back(static_cast<uint8_t*>(p));}
    if(backend>=2){
      for(int d=0;d<2;++d){
        rings[d]=std::make_unique<RawUring>();rings[d]->initialize(disk_depth[d]);
        resources.ring_mapping_bytes+=rings[d]->mapped_bytes();resources.ring_mapping_page_bytes+=rings[d]->mapped_page_bytes();
        resources.sq_entries+=rings[d]->depth;resources.cq_entries+=rings[d]->cq_depth;
        uint64_t reg_start=now_ns();
        if(backend>=3){rings[d]->register_file(fds[d]);++resources.registered_files;}
        if(backend>=4){
          std::vector<iovec>vec(disk_depth[d]);int base=d?disk_depth[0]:0;
          for(int i=0;i<disk_depth[d];++i)vec[i]={buffers[base+i],PAGE*256};
          rings[d]->register_buffers(vec.data(),unsigned(vec.size()));
          resources.registered_buffers+=vec.size();resources.registered_buffer_bytes+=uint64_t(vec.size())*PAGE*256;
        }
        resources.register_wall_ns+=now_ns()-reg_start;
      }
      for(int d=0;d<2;++d)threads.emplace_back([this,d]{uring_worker(d);});
    }
    else for(int i=0;i<limit;++i)threads.emplace_back([this,i]{worker(size_t(i));});
    resources.setup_wall_ns=now_ns()-setup_start;
  }
  void complete(Job&job,IoEvent&ev,uint8_t*buffer,size_t got,int error){
    job.batch->bytes.fetch_add(got,std::memory_order_relaxed);job.data.completion_observed_ns=ev.read_end_ns;
    if(error)job.batch->fail(error);
    else {
      uint64_t w=job.profile?now_ns():0,c=job.profile?cpu_ns():0;
      for(const auto&r:job.pages){const auto*src=buffer+((r.key&PAGE_MASK)-job.first)*PAGE;std::memcpy(job.out+r.output_index*PAGE,src,PAGE);}
      if(job.profile){job.data.copy_cpu_ns=cpu_ns()-c;job.data.copy_wall_ns=now_ns()-w;}
      if(cache.capacity){
        w=job.profile?now_ns():0;c=job.profile?cpu_ns():0;
        for(const auto&r:job.pages){const auto*src=buffer+((r.key&PAGE_MASK)-job.first)*PAGE;cache.put(r.key,src);}
        if(job.profile){job.data.cache_put_cpu_ns=cpu_ns()-c;job.data.cache_put_wall_ns=now_ns()-w;}
      }
    }
    ev.copy_end_ns=now_ns();if(job.event)*job.event=ev;if(job.detail)*job.detail=job.data;job.batch->finish();
  }
  IoEvent event_for(Job&job,size_t worker){IoEvent ev{};ev.enqueue_ns=job.enqueue;ev.start_ns=now_ns();ev.disk=job.disk;ev.first_page=job.first;ev.length_pages=job.length;ev.requested_pages=job.pages.size();ev.worker=worker;return ev;}
  void worker(size_t id){
    int q=backend?(id<size_t(disk_depth[0])?0:1):0;
    char name[16];if(backend)std::snprintf(name,sizeof(name),"ioD%d_%02zu",q,q?id-size_t(disk_depth[0]):id);else std::snprintf(name,sizeof(name),"ioS%02zu",id);pthread_setname_np(pthread_self(),name);
    for(;;){
      Job job;
      {std::unique_lock<std::mutex>lock(mu);cv[q].wait(lock,[&]{return stop||!jobs[q].empty();});if(stop&&jobs[q].empty())return;job=std::move(jobs[q].front());jobs[q].pop_front();space.notify_all();}
      IoEvent ev=event_for(job,id);job.data.buffer_slot=id;job.data.submit_batch_size=1;
      ev.read_begin_ns=now_ns();size_t total=job.length*PAGE,got=0;int error=0;
      while(got<total){
        uint64_t w=job.profile?now_ns():0,c=job.profile?cpu_ns():0;
        ssize_t n=::pread(fds[job.disk],buffers[id]+got,total-got,off_t(job.first*PAGE+got));
        if(job.profile){job.data.read_cpu_ns+=cpu_ns()-c;job.data.read_syscall_wall_ns+=now_ns()-w;++job.data.read_syscall_calls;}
        if(n<0){if(errno==EINTR)continue;error=errno;break;}
        if(n==0){error=EIO;break;}
        got+=size_t(n);if(got<total && (got%PAGE)){error=EIO;break;}
      }
      ev.read_end_ns=now_ns();complete(job,ev,buffers[id],got,error);
    }
  }
  void uring_worker(int disk){
    char name[16];std::snprintf(name,sizeof(name),"ioU%d",disk);pthread_setname_np(pthread_self(),name);
    RawUring&r=*rings[disk];int depth=disk_depth[disk],base=disk?disk_depth[0]:0;
    std::vector<Job>active(depth);std::vector<IoEvent>events(depth);std::vector<bool>busy(depth,false);size_t outstanding=0;
    for(;;){
      std::vector<int>added;added.reserve(depth);
      {std::unique_lock<std::mutex>lock(mu);
        if(!outstanding)cv[disk].wait(lock,[&]{return stop||!jobs[disk].empty();});
        if(stop&&jobs[disk].empty()&&!outstanding)return;
        for(int s=0;s<depth&&!jobs[disk].empty();++s)if(!busy[s]){active[s]=std::move(jobs[disk].front());jobs[disk].pop_front();busy[s]=true;++outstanding;added.push_back(s);events[s]=event_for(active[s],disk);active[s].data.buffer_slot=base+s;}
        space.notify_all();
      }
      if(!added.empty()){
        uint64_t c=cpu_ns();
        for(int s:added){events[s].read_begin_ns=now_ns();r.add(s,fds[disk],buffers[base+s],unsigned(active[s].length*PAGE),active[s].first*PAGE);}
        if(r.submit(added.size())<0)std::abort(); // Fatal ring syscall failure: do not expose buffers as completed.
        uint64_t cost=cpu_ns()-c;
        for(size_t i=0;i<added.size();++i){auto&d=active[added[i]].data;d.submit_cpu_share_ns=cost/added.size()+(i<cost%added.size());d.submit_batch_size=added.size();}
      }
      uint64_t c=cpu_ns();if(r.wait_one()<0)std::abort();
      std::vector<std::pair<int,int>>done;done.reserve(depth);uint64_t tag;int result;
      while(r.pop(tag,result)){if(tag>=unsigned(depth)||!busy[tag])std::abort();events[tag].read_end_ns=now_ns();done.emplace_back(int(tag),result);}
      uint64_t cost=cpu_ns()-c;
      for(size_t i=0;i<done.size();++i){int s=done[i].first,res=done[i].second;auto&job=active[s];job.data.reap_cpu_share_ns=cost/done.size()+(i<cost%done.size());
        int err=res<0?-res:(uint64_t(res)!=job.length*PAGE?EIO:0);complete(job,events[s],buffers[base+s],res>0?size_t(res):0,err);busy[s]=false;--outstanding;
      }
    }
  }
};
}

extern "C" void* io_create_ex(const char*p0,const char*p1,int workers,uint64_t cache_bytes,int backend,int inflight){
  try{auto p=std::make_unique<Context>();p->initialize(p0,p1,workers,cache_bytes,backend,inflight);return p.release();}
  catch(const std::system_error&e){errno=e.code().value();return nullptr;}
  catch(const std::invalid_argument&){errno=EINVAL;return nullptr;}
  catch(const std::bad_alloc&){errno=ENOMEM;return nullptr;}
  catch(...){if(!errno)errno=EIO;return nullptr;}
}
extern "C" void* io_create(const char*p0,const char*p1,int workers,uint64_t cache_bytes){return io_create_ex(p0,p1,workers,cache_bytes,0,workers);}
extern "C" int io_get_resources(void*ptr,IoResources*out){if(!ptr||!out){errno=EINVAL;return -1;}*out=static_cast<Context*>(ptr)->resources;return 0;}
extern "C" void io_destroy(void*ptr){delete static_cast<Context*>(ptr);}
extern "C" int io_read_ex(void*ptr,const uint64_t*keys,size_t n,uint8_t*out,int gap_pages,int max_extent_pages,IoStats*stats,IoEvent*events,size_t maxevents,IoTelemetry*telemetry,IoDetail*details,size_t maxdetails){
  uint64_t caller_start_cpu=cpu_ns();if(telemetry)*telemetry={};
  if(!stats){errno=EINVAL;return -1;}*stats={};stats->start_ns=now_ns();stats->pages=n;
  if(!ptr||(!keys&&n)||(!out&&n)||(!events&&maxevents)||(!details&&maxdetails)||n>std::numeric_limits<size_t>::max()/PAGE||gap_pages<0||gap_pages>255||max_extent_pages<1||max_extent_pages>256){stats->error=EINVAL;stats->done_ns=now_ns();errno=EINVAL;return -1;}
  auto*c=static_cast<Context*>(ptr);stats->cache_capacity=c->cache.capacity;
  if(telemetry){telemetry->version=1;telemetry->backend=c->backend;telemetry->worker_budget=c->worker_budget;telemetry->actual_threads=c->actual_threads;telemetry->inflight_limit=c->inflight;telemetry->buffer_bytes=c->inflight*PAGE*256;}
  // Validate the entire input before modifying output or enqueueing work.
  for(size_t i=0;i<n;++i)if((keys[i]>>38)>1||(i&&keys[i]<=keys[i-1])){stats->error=EINVAL;stats->done_ns=now_ns();errno=EINVAL;return -1;}
  try {
    auto batch=std::make_shared<Batch>();std::vector<Job>pending;
    for(size_t i=0;i<n;++i){
      if(c->cache.get(keys[i],out+i*PAGE)){++stats->hits;continue;}
      uint64_t disk=keys[i]>>38,page=keys[i]&PAGE_MASK;
      bool merge=!pending.empty()&&pending.back().disk==disk&&page-(pending.back().first+pending.back().length)<=uint64_t(gap_pages)&&page-pending.back().first<uint64_t(max_extent_pages);
      if(!merge){pending.emplace_back();auto&j=pending.back();j.batch=batch;j.out=out;j.disk=disk;j.first=page;j.length=1;}
      auto&j=pending.back();j.length=page-j.first+1;j.pages.push_back({i,keys[i]});
    }
    // Input keys sort all file-0 pages before file-1 pages. Interleave their
    // extents so the shared bounded queue can keep both devices supplied.
    // Each file retains ascending address order and output_index is unchanged.
    const size_t split=size_t(std::find_if(pending.begin(),pending.end(),
        [](const Job&j){return j.disk==1;})-pending.begin());
    if(split>0 && split<pending.size()){
      std::vector<Job>interleaved;interleaved.reserve(pending.size());
      size_t i=0,j=split;
      while(i<split || j<pending.size()){
        if(i<split)interleaved.push_back(std::move(pending[i++]));
        if(j<pending.size())interleaved.push_back(std::move(pending[j++]));
      }
      pending.swap(interleaved);
    }
    stats->extents=pending.size();stats->events_written=std::min(maxevents,pending.size());
    std::vector<size_t>indices[2];for(size_t i=0;i<pending.size();++i)indices[c->backend?pending[i].disk:0].push_back(i);
    uint64_t eligible=now_ns();
    if(telemetry){telemetry->build_wall_ns=eligible-stats->start_ns;telemetry->build_cpu_ns=cpu_ns()-caller_start_cpu;}
    // Queue ownership begins only after all potentially throwing allocations above.
    batch->remaining=pending.size();
    size_t submitted=0;
    uint64_t submit_wall=now_ns(),submit_cpu=cpu_ns();
    try {
      size_t pos[2]={0,0};int next=0;
      while(submitted<pending.size()){
        std::unique_lock<std::mutex>lock(c->mu);
        auto available=[&](int q){return pos[q]<indices[q].size()&&c->jobs[q].size()<c->queue_limit[q];};
        if(!available(0)&&!available(1)){
          uint64_t w=now_ns(),cp=cpu_ns();c->space.wait(lock,[&]{return c->stop||available(0)||available(1);});
          if(telemetry){telemetry->credit_wait_cpu_ns+=cpu_ns()-cp;telemetry->credit_wait_wall_ns+=now_ns()-w;}
        }
        if(c->stop)throw std::runtime_error("context stopped");
        int q=available(next)?next:1-next;auto&j=pending[indices[q][pos[q]++]];
        j.event=submitted<maxevents?events+submitted:nullptr;j.detail=submitted<maxdetails?details+submitted:nullptr;
        j.profile=telemetry||j.detail;
        j.enqueue=eligible;j.data.eligible_ns=eligible;j.data.admitted_ns=now_ns();j.data.queue_depth_at_admit=c->jobs[q].size();j.data.backend=c->backend;
        c->jobs[q].push_back(std::move(j));++submitted;next=1-q;lock.unlock();c->cv[q].notify_one();
      }
    }catch(...){
      batch->fail(ENOMEM);
      {std::lock_guard<std::mutex>lock(batch->mu);batch->remaining-=pending.size()-submitted;if(!batch->remaining)batch->cv.notify_one();}
    }
    if(telemetry){telemetry->submit_cpu_ns=cpu_ns()-submit_cpu;telemetry->submit_wall_ns=now_ns()-submit_wall;}
    uint64_t drain_wall=now_ns(),drain_cpu=cpu_ns();
    {std::unique_lock<std::mutex>lock(batch->mu);batch->cv.wait(lock,[&]{return batch->remaining==0;});}
    if(telemetry){telemetry->drain_wait_cpu_ns=cpu_ns()-drain_cpu;telemetry->drain_wait_wall_ns=now_ns()-drain_wall;telemetry->details_written=std::min(maxdetails,submitted);}
    stats->read_bytes=batch->bytes.load();stats->error=batch->error.load();stats->events_written=std::min(maxevents,submitted);
    stats->cache_entries=c->cache.entries();stats->done_ns=now_ns();if(telemetry)telemetry->caller_cpu_ns=cpu_ns()-caller_start_cpu;if(stats->error){errno=int(stats->error);return -1;}return 0;
  }catch(const std::bad_alloc&){stats->error=ENOMEM;}catch(...){stats->error=EIO;}
  stats->cache_entries=c->cache.entries();stats->done_ns=now_ns();errno=int(stats->error);return -1;
}
extern "C" int io_read(void*ptr,const uint64_t*keys,size_t n,uint8_t*out,int gap_pages,int max_extent_pages,IoStats*stats,IoEvent*events,size_t maxevents){return io_read_ex(ptr,keys,n,out,gap_pages,max_extent_pages,stats,events,maxevents,nullptr,nullptr,0);}

extern "C" void gather_records(const uint8_t*pages,const int64_t*page_indices,const int64_t*within,uint8_t*records,size_t n){
  for(size_t i=0;i<n;++i){const uint8_t*src=pages+page_indices[i]*PAGE+within[i];std::memcpy(records+i*132,src,132);}
}
