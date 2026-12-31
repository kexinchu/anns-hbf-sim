// Sorted unique 4 KiB pages are packed in caller order. Adjacent pages share a
// pread. Completed operations release queue slots immediately.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>
namespace {
constexpr size_t page=4096;
constexpr int max_depth=512;
class Reader {
public:
    int fd=-1;
    aio_context_t ctx=0;
    int depth=64;
    uint64_t bytes=0, ns=0, requests=0;
    std::vector<iocb> cbs;
    std::vector<iocb*> list;
    std::vector<io_event> events{static_cast<size_t>(max_depth)};
    ~Reader(){if(ctx)syscall(SYS_io_destroy,ctx); if(fd>=0)close(fd);}
    int run(const int* ids,int count,unsigned char* out) {
        const auto start=std::chrono::steady_clock::now();
        if(count<=0)return count==0?0:EINVAL;
        if(uintptr_t(out)%page)return EINVAL;
        cbs.resize(count);
        list.resize(count);
        int len=0;
        for(int i=0;i<count;) {
            if(ids[i]<0 || (i>0 && ids[i]<=ids[i-1]))return EINVAL;
            int end=i+1;
            while(end<count && end-i<32 && ids[end]==ids[end-1]+1)++end;
            auto& cb=cbs[len];
            cb={}; cb.aio_lio_opcode=IOCB_CMD_PREAD; cb.aio_fildes=fd;
            cb.aio_buf=uintptr_t(out)+i*page; cb.aio_offset=int64_t(ids[i])*page;
            cb.aio_data=cb.aio_nbytes=(end-i)*page;
            list[len++]=&cb; i=end;
        }
        int issued=0,done=0,err=0;
        while(done<issued || (!err && issued<len)) {
            int space=std::min(len-issued,depth-(issued-done));
            if(!err && space) {
                long sent=syscall(SYS_io_submit,ctx,space,list.data()+issued);
                if(sent>0)issued+=sent;
                else if(sent<0 && errno==EINTR)continue;
                else if((sent==0 || errno==EAGAIN) && done<issued){}
                else err=sent==0?EIO:errno;
            }
            if(done==issued)continue;
            long got=syscall(SYS_io_getevents,ctx,1,issued-done,events.data(),nullptr);
            if(got<0 && errno==EINTR)continue;
            if(got<=0)return got==0?EIO:errno;
            done+=got;
            for(int j=0;j<got;j++)
                if(events[j].res!=static_cast<int64_t>(events[j].data))
                    err=events[j].res<0?int(-events[j].res):EIO;
        }
        if(err)return err;
        ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        requests+=len; bytes+=count*page;
        return 0;
    }
};
}
extern "C" int create_reader(const char*path, void** handle) {
    auto r=std::make_unique<Reader>();
    r->fd=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC);
    if(r->fd<0 || syscall(SYS_io_setup,max_depth,&r->ctx)<0)return errno;
    *handle=r.release();return 0;
}
extern "C" int set_depth(Reader*r,int d) {
    if(d<1||d>max_depth)return EINVAL;
    r->depth=d;return 0;
}
extern "C" int read_pages(Reader*r,const int*pages,int n,unsigned char*out) {return r->run(pages,n,out);}
extern "C" void read_counters(Reader*r,uint64_t*stats) {stats[0]=r->bytes;stats[1]=r->ns;stats[2]=r->requests;}
extern "C" void close_reader(Reader*r){delete r;}
