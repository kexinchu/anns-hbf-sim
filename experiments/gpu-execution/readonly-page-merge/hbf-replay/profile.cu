#include "../pages.cu"

__global__ void stamp_kernel(unsigned long long* dst) { *dst = global_ns(); }
extern "C" int stamp(cudaStream_t stream, unsigned long long* dst) {
    stamp_kernel<<<1,1,0,stream>>>(dst);
    return cudaGetLastError();
}

extern "C" int profile_pages(cudaStream_t stream, const float4* image, const float4* queries,
    const int* ids, const int* keys, const int64_t* order, int nq, int width, int sets, int k,
    bool grouped, float* distances, int* requests, int* lookups, int* top,
    int* pages, unsigned long long* times, unsigned long long* ends) {
    FillTrace trace{pages,times,ends};
    if (grouped)
        read_score<true,true><<<sets,warp,0,stream>>>(image,queries,ids,keys,order,nq*width,
            width,distances,requests,lookups,trace);
    else
        read_score<false,true><<<sets,warp,0,stream>>>(image,queries,ids,keys,order,nq*width,
            width,distances,requests,lookups,trace);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    topk_ids<<<nq,64,0,stream>>>(ids,distances,width,k,top);
    return cudaGetLastError();
}
