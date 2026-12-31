#include <cuda_fp16.h>

typedef unsigned long long Key;
constexpr Key empty_key = ~0ULL;

__device__ float squared_l2(const half* x, const float* q) {
    float sum = 0;
    for (int d = threadIdx.x % 32; d < 512; d += 32) {
        float delta = __half2float(x[d]) - q[d];
        sum = fmaf(delta, delta, sum);
    }
    for (int stride = 16; stride; stride /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, stride);
    return sum;
}

extern "C" __global__ void rate_heads(const half* x, const float* q, int n, float* out) {
    int h = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    if (h >= n) return;
    float s = squared_l2(x + h * 512, q + blockIdx.y * 512);
    if (threadIdx.x % 32 == 0) out[blockIdx.y*n + h] = s;
}

// Physical postings are page-aligned, and contain interleaved 4-byte IDs and FP16 rows.
extern "C" __global__ void descriptors(const int* rank, const float* scores, const int* lengths,
    int nhead, int width, int probes, float ratio, int* req_pages) {
    int k=threadIdx.x+blockDim.x*blockIdx.x, q=blockIdx.y;
    if(k>=probes) return;
    int h=rank[q*width+k];
    float threshold=scores[q*nhead+rank[q*width]] * ratio;
    req_pages[q*probes+k] = (threshold > 0.1f && scores[q*nhead+h] > threshold)
                            ? 0 : (lengths[h]*1028+4095)/4096;
}

extern "C" __global__ void scan_list(const unsigned char* image, const int* ends, const int* rank,
    const int* lengths, const float* q, int width, int probes, int span, Key* partial) {
    extern __shared__ Key keys[];
    int b=blockIdx.y, k=blockIdx.x, slot=b*probes+k, t=threadIdx.x;
    int head=rank[b*width+k], begin=slot == 0 ? 0 : ends[slot-1];
    int n=ends[slot]>begin ? lengths[head] : 0;
    const unsigned char* list=image+(size_t)begin*4096;
    for(int j=t;j<span;j+=blockDim.x) keys[j]=empty_key;
    __syncthreads();
    for(int j=t/32;j<n;j+=blockDim.x/32){
        const unsigned char* item=list+j*1028;
        float s=squared_l2((const half*)(item+4),q+b*512);
        if(t%32==0) keys[j]=((Key)__float_as_uint(s)<<32)|*(const unsigned*)item;
    }
    __syncthreads();
    for(int window=2;window<=span;window*=2)
        for(int stride=window/2;stride;stride/=2){
            for(int i=t;i<span;i+=blockDim.x){
                int j=i^stride;
                if(j>i && ((keys[i]>keys[j])==((i&window)==0))){
                    Key s=keys[i]; keys[i]=keys[j]; keys[j]=s;
                }
            }
            __syncthreads();
        }
    if(t<10) partial[slot*10+t]=keys[t];
}

extern "C" __global__ void merge(const Key* partial,const int* rank,const float* scores,
                                const int* head_ids,int nhead,int width,int probes,int* out) {
    __shared__ Key cache[128];
    __shared__ Key previous;
    int b=blockIdx.x,t=threadIdx.x;
    if(t==0) previous=empty_key;
    __syncthreads();
    // Repeated copies of a data ID have identical FP16 bytes and distance.
    for(int r=0;r<10;r++){
        Key best=empty_key;
        for(int i=t;i<(probes+1)*10;i+=blockDim.x){
            Key v;
            if(i<probes*10) v=partial[b*probes*10+i];
            else {
                int head=rank[b*width+i-probes*10];
                v=((Key)__float_as_uint(scores[b*nhead+head])<<32)|(unsigned)head_ids[head];
            }
            if ((r==0 || v>previous) && v<best) best=v;
        }
        cache[t]=best;
        __syncthreads();
        for(int step=64;step;step/=2){
            if(t<step && cache[t+step]<cache[t]) cache[t]=cache[t+step];
            __syncthreads();
        }
        if(t==0){previous=cache[0]; out[b*10+r]=(int)cache[0];}
        __syncthreads();
    }
}

extern "C" __global__ void rate_selected(const half* x,const float* query,const int* ids,int width,
                                         int nhead,float* scores) {
    int j=(blockIdx.x*blockDim.x+threadIdx.x)/32, b=blockIdx.y;
    if (j>=width) return;
    int h=ids[b*width+j];
    float value=squared_l2(x+h*512,query+b*512);
    if(threadIdx.x%32==0) scores[b*nhead+h]=value;
}
