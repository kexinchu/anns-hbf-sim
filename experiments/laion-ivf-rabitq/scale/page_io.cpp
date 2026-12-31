// Linux native AIO with O_DIRECT, one reusable queue. Buffers are 4 KiB aligned.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <algorithm>
#include <cstdint>
#include <array>

namespace {
constexpr int depth = 32;
aio_context_t ctx = 0;
int fd = -1;
}
extern "C" int disk_open(const char *path) {
    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return errno;
    return syscall(SYS_io_setup, depth, &ctx) < 0 ? errno : 0;
}
extern "C" int disk_read(const int32_t *ids, int n, unsigned char *out) {
    std::array<iocb,depth> cbs;
    std::array<iocb*,depth> ptrs;
    std::array<io_event,depth> events;
    for (int off = 0; off < n; off += depth) {
        int count = std::min(depth,n-off);
        for (int j=0;j<count;++j) {
            auto &cb = cbs[j];
            cb = {};
            cb.aio_lio_opcode = IOCB_CMD_PREAD;
            cb.aio_fildes = fd;
            cb.aio_buf = reinterpret_cast<uintptr_t>(out+size_t(off+j)*4096);
            cb.aio_offset = int64_t(ids[off+j])*4096;
            cb.aio_nbytes = 4096;
            ptrs[j] = &cb;
        }
        int issued = 0;
        while (issued < count) {
            int got = syscall(SYS_io_submit,ctx,count-issued,ptrs.data()+issued);
            if (got <= 0) return got < 0 ? errno : EIO;
            issued += got;
        }
        int done = 0;
        while (done < count) {
            int got = syscall(SYS_io_getevents,ctx,1,count-done,events.data(),nullptr);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return errno ? errno : EIO;
            for (int j=0;j<got;++j) if (events[j].res != 4096) return EIO;
            done += got;
        }
    }
    return 0;
}
extern "C" void disk_close() {
    if (ctx) syscall(SYS_io_destroy,ctx);
    if (fd >= 0) close(fd);
    ctx = 0;
    fd = -1;
}
