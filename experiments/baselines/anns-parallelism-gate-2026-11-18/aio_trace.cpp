#include <linux/aio_abi.h>
#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sys/syscall.h>
#include <unistd.h>
using Ctx=unsigned long;
struct Event {uint64_t kind,begin,end,ctx,offset,bytes,qid,tid;};
static Event events[1000000];
static std::atomic<uint64_t> ne{0},req{0},bytes{0},waitns{0},submitns{0},calls{0},peak{0};
static std::atomic<long> active{0};
static std::atomic<int> enabled{0},tracing{0};
static thread_local uint64_t qid=UINT64_MAX;
static auto ns(){return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void log(uint64_t kind,uint64_t a,uint64_t b,Ctx c,iocb* cb){if(!tracing)return;auto i=ne.fetch_add(1);if(i<1000000)events[i]={kind,a,b,c,(uint64_t)cb->aio_offset,cb->aio_nbytes,qid,(uint64_t)syscall(SYS_gettid)};}
static void* h=nullptr;static std::once_flag once;
static void init(){std::call_once(once,[]{h=dlopen("/home/kexin/GPU-CPU-ANNS/external/diskann_env/lib/python3.11/site-packages/diskannpy.libs/libaio-8c118d5e.so.1.0.1",RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"aio trace dlopen failed\n");abort();}});}
extern "C" int io_submit(Ctx c,long n,iocb** cb){init();using Fn=int(*)(Ctx,long,iocb**);static Fn f=(Fn)dlsym(h,"io_submit");if(!enabled)return f(c,n,cb);auto a=ns();int ret=f(c,n,cb);auto b=ns();submitns+=b-a;calls++;if(ret>0){req+=ret;auto x=active.fetch_add(ret)+ret;auto old=peak.load();while((uint64_t)x>old&&!peak.compare_exchange_weak(old,x)){}for(int i=0;i<ret;i++){bytes+=cb[i]->aio_nbytes;log(1,a,b,c,cb[i]);}}return ret;}
extern "C" int io_getevents(Ctx c,long mn,long n,io_event* ev,timespec* timeout){init();using Fn=int(*)(Ctx,long,long,io_event*,timespec*);static Fn f=(Fn)dlsym(h,"io_getevents");if(!enabled)return f(c,mn,n,ev,timeout);auto a=ns();int ret=f(c,mn,n,ev,timeout);auto b=ns();waitns+=b-a;if(ret>0){active-=ret;for(int i=0;i<ret;i++)log(2,a,b,c,(iocb*)ev[i].obj);}return ret;}
extern "C" void trace_config(int on,int detail){enabled=0;ne=0;req=0;bytes=0;waitns=0;submitns=0;calls=0;peak=0;active=0;tracing=detail;enabled=on;}
extern "C" void trace_qid(uint64_t q){qid=q;}
extern "C" void trace_stats(uint64_t* p){p[0]=req;p[1]=bytes;p[2]=waitns;p[3]=submitns;p[4]=calls;p[5]=peak;p[6]=active;p[7]=ne;}
extern "C" int trace_save(const char* path){auto n=ne.load();if(n>1000000)return -1;FILE* f=fopen(path,"wb");if(!f)return -2;auto written=fwrite(events,sizeof(Event),n,f);fclose(f);return written==n?0:-3;}
