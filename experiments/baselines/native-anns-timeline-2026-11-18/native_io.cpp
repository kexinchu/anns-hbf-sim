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
#include <stdexcept>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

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
}
static_assert(sizeof(IoStats)==80 && sizeof(IoEvent)==80, "ABI layout");
namespace {
constexpr uint64_t PAGE=4096, FILE_BIT=1ull<<38, PAGE_MASK=FILE_BIT-1;
uint64_t now_ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t); return uint64_t(t.tv_sec)*1000000000ull+t.tv_nsec; }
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
  uint64_t enqueue=0,disk=0,first=0,length=0;
  std::vector<Requested> pages;
};
struct Context {
  int fds[2]={-1,-1};Cache cache;bool stop=false;
  std::mutex mu;std::condition_variable cv,space;
  std::deque<Job> jobs;size_t queue_limit=0;
  std::vector<std::thread> threads;std::vector<uint8_t*>buffers;
  ~Context(){
    {std::lock_guard<std::mutex>lock(mu);stop=true;}cv.notify_all();space.notify_all();
    for(auto&t:threads)if(t.joinable())t.join();
    for(auto*p:buffers)std::free(p);
    for(int fd:fds)if(fd>=0)::close(fd);
  }
  void initialize(const char*p0,const char*p1,int workers,uint64_t budget){
    if(!p0||!p1||workers<1||workers>128)throw std::invalid_argument("invalid io_create arguments");
    fds[0]=::open(p0,O_RDONLY|O_DIRECT|O_CLOEXEC);if(fds[0]<0)throw std::runtime_error("open file 0");
    fds[1]=::open(p1,O_RDONLY|O_DIRECT|O_CLOEXEC);if(fds[1]<0)throw std::runtime_error("open file 1");
    cache.initialize(budget);queue_limit=size_t(workers)*4;
    for(int i=0;i<workers;++i){void*p=nullptr;int e=posix_memalign(&p,PAGE,PAGE*256);if(e){errno=e;throw std::bad_alloc();}buffers.push_back(static_cast<uint8_t*>(p));}
    for(int i=0;i<workers;++i)threads.emplace_back([this,i]{worker(size_t(i));});
  }
  void worker(size_t id){
    for(;;){
      Job job;
      {std::unique_lock<std::mutex>lock(mu);cv.wait(lock,[&]{return stop||!jobs.empty();});if(stop&&jobs.empty())return;job=std::move(jobs.front());jobs.pop_front();space.notify_one();}
      IoEvent ev{};ev.enqueue_ns=job.enqueue;ev.start_ns=now_ns();ev.disk=job.disk;ev.first_page=job.first;ev.length_pages=job.length;ev.requested_pages=job.pages.size();ev.worker=id;
      ev.read_begin_ns=now_ns();size_t total=job.length*PAGE,got=0;int error=0;
      while(got<total){
        ssize_t n=::pread(fds[job.disk],buffers[id]+got,total-got,off_t(job.first*PAGE+got));
        if(n<0){if(errno==EINTR)continue;error=errno;break;}
        if(n==0){error=EIO;break;}
        got+=size_t(n);if(got<total && (got%PAGE)){error=EIO;break;}
      }
      ev.read_end_ns=now_ns();job.batch->bytes.fetch_add(got,std::memory_order_relaxed);
      if(error)job.batch->fail(error);
      else {
        for(const auto&r:job.pages){const auto*src=buffers[id]+((r.key&PAGE_MASK)-job.first)*PAGE;std::memcpy(job.out+r.output_index*PAGE,src,PAGE);cache.put(r.key,src);}
      }
      ev.copy_end_ns=now_ns();if(job.event)*job.event=ev;job.batch->finish();
    }
  }
};
}

extern "C" void* io_create(const char*p0,const char*p1,int workers,uint64_t cache_bytes){
  try{auto p=std::make_unique<Context>();p->initialize(p0,p1,workers,cache_bytes);return p.release();}
  catch(const std::invalid_argument&){errno=EINVAL;return nullptr;}
  catch(const std::bad_alloc&){errno=ENOMEM;return nullptr;}
  catch(...){if(!errno)errno=EIO;return nullptr;}
}
extern "C" void io_destroy(void*ptr){delete static_cast<Context*>(ptr);}
extern "C" int io_read(void*ptr,const uint64_t*keys,size_t n,uint8_t*out,int gap_pages,int max_extent_pages,IoStats*stats,IoEvent*events,size_t maxevents){
  if(!stats){errno=EINVAL;return -1;}*stats={};stats->start_ns=now_ns();stats->pages=n;
  if(!ptr||(!keys&&n)||(!out&&n)||(!events&&maxevents)||n>std::numeric_limits<size_t>::max()/PAGE||gap_pages<0||gap_pages>255||max_extent_pages<1||max_extent_pages>256){stats->error=EINVAL;stats->done_ns=now_ns();errno=EINVAL;return -1;}
  auto*c=static_cast<Context*>(ptr);stats->cache_capacity=c->cache.capacity;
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
    // Queue ownership begins only after all potentially throwing allocations above.
    batch->remaining=pending.size();
    size_t submitted=0;
    try {
      for(size_t i=0;i<pending.size();++i){
        auto&j=pending[i];j.event=i<maxevents?events+i:nullptr;j.enqueue=now_ns();
        std::unique_lock<std::mutex>lock(c->mu);c->space.wait(lock,[&]{return c->stop||c->jobs.size()<c->queue_limit;});
        if(c->stop)throw std::runtime_error("context stopped");c->jobs.push_back(std::move(j));++submitted;lock.unlock();c->cv.notify_one();
      }
    }catch(...){
      batch->fail(ENOMEM);
      {std::lock_guard<std::mutex>lock(batch->mu);batch->remaining-=pending.size()-submitted;if(!batch->remaining)batch->cv.notify_one();}
    }
    {std::unique_lock<std::mutex>lock(batch->mu);batch->cv.wait(lock,[&]{return batch->remaining==0;});}
    stats->read_bytes=batch->bytes.load();stats->error=batch->error.load();stats->events_written=std::min(maxevents,submitted);
    stats->cache_entries=c->cache.entries();stats->done_ns=now_ns();if(stats->error){errno=int(stats->error);return -1;}return 0;
  }catch(const std::bad_alloc&){stats->error=ENOMEM;}catch(...){stats->error=EIO;}
  stats->cache_entries=c->cache.entries();stats->done_ns=now_ns();errno=int(stats->error);return -1;
}

extern "C" void gather_records(const uint8_t*pages,const int64_t*page_indices,const int64_t*within,uint8_t*records,size_t n){
  for(size_t i=0;i<n;++i){const uint8_t*src=pages+page_indices[i]*PAGE+within[i];std::memcpy(records+i*132,src,132);}
}
