#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <unistd.h>
#include <omp.h>

/* Offsets point to disjoint, page-aligned regions of a query's buffer. */
int read_runs(int fd, unsigned char *cache, const int64_t *page,
              const int64_t *length, int count, int workers) {
    int error = 0;
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(max:error)
    for (int i = 0; i < count; ++i) {
        const int64_t offset = page[i] * 4096;
        const size_t bytes = length[i] * 4096;
        ssize_t received;
        do {
            received = pread(fd, cache + offset, bytes, offset);
        } while (received < 0 && errno == EINTR);
        if (received != (ssize_t)bytes) error = received < 0 ? errno : EIO;
    }
    return error;
}
