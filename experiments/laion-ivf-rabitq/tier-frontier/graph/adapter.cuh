// HBF serving adapter for BANG-Base. A mapped host file supplies the functional
// page image. Media service time is reconstructed from the emitted parent trace.
#include <cuda_fp16.h>
#include <array>
#include <chrono>
#include <fstream>
#include <vector>
#include <sys/stat.h>
#include <sys/mman.h>

namespace graph_page {
struct Transfer {
    int slot;
    unsigned char page[4096];
};
static const unsigned char* image;
static size_t image_bytes;
static Transfer* staging;
static Transfer* device;
static int capacity;

// In the software-path run collect disjoint fixture intervals. No client or
// search work from before publication or after transfer is removed. The
// independent sort fence is accounted as a possible overlap with sense.
static std::vector<std::array<int64_t, 7>> cuts;
static int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void save_cuts() {
    if (cuts.empty()) return;
    std::ofstream f(getenv("BANG_CUTS"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(cuts.data()), cuts.size()*sizeof(cuts[0]));
    if (!f) abort();
}
static void begin(cudaStream_t sort_stream, bool seed) {
    if (!getenv("BANG_CUTS")) return;
    if (cuts.empty()) { atexit(save_cuts); cuts.reserve(150000); }
    if (seed) gpuErrchk(cudaDeviceSynchronize());
    const auto ready = now();
    if (!seed) gpuErrchk(cudaStreamSynchronize(sort_stream));
    cuts.push_back({ready, now(), -1, -1, -1, -1, -1});
}

void init(int b) {
    const char* path = getenv("BANG_HBF_IMAGE");
    if (!path) return;
    if (image) { if (capacity != b) abort(); return; }
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) abort();
    image_bytes = st.st_size;
    image = static_cast<const unsigned char*>(mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (image == MAP_FAILED) abort();
    gpuErrchk(cudaMallocHost(&staging, b*sizeof(Transfer)));
    gpuErrchk(cudaMalloc(&device, b*sizeof(Transfer)));
    capacity = b;
}
void fetch(int query, unsigned node) {
    if (getenv("BANG_CUTS")) {
        if (capacity != 4 || query < 0 || query >= 4) abort();
        cuts.back()[3 + query] = node;
    }
    const size_t page = node / 3;
    if ((page + 1)*4096 > image_bytes) abort();
    staging[query].slot = node % 3;
    memcpy(staging[query].page, image + page*4096, 4096);
}
template<bool seed, typename T>
__global__ void unpack_page(const Transfer* pages, unsigned* neighbors, unsigned* counts,
                            T* raw, unsigned start_id) {
    const int q = blockIdx.x;
    const int t = threadIdx.x;
    int slot = pages[q].slot;
    if (slot < 0) { if (!t) counts[q] = 0; return; }
    // FP16[512], uint32 degree, uint32 neighbors[64].
    const unsigned char* record = pages[q].page + 1284*slot;
    const auto* fp = reinterpret_cast<const __half*>(record);
    const auto* adj = reinterpret_cast<const unsigned*>(record + 1024);
    unsigned count = adj[0];
    if (!t) {
        counts[q] = count + unsigned(seed);
        if (seed) neighbors[q*65] = start_id;
    }
    if (t < count) neighbors[q*65 + t + unsigned(seed)] = adj[1+t];
    for (int i=t; i<512; i+=blockDim.x) raw[q*512+i] = static_cast<T>(__half2float(fp[i]));
}
template<bool seed, typename T>
void deliver(int n, unsigned* neighbors, unsigned* counts, T* raw, cudaStream_t stream, unsigned medoid=0) {
    gpuErrchk(cudaMemcpyAsync(device, staging, n*sizeof(Transfer), cudaMemcpyHostToDevice, stream));
    if (getenv("BANG_CUTS")) {
        gpuErrchk(cudaStreamSynchronize(stream));
        cuts.back()[2] = now();
    }
    unpack_page<seed,T><<<n,128,0,stream>>>(device, neighbors, counts, raw, medoid);
    gpuErrchk(cudaPeekAtLastError());
}
}
