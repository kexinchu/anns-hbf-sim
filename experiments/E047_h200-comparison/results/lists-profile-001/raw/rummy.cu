#include <cuda_fp16.h>
extern "C" __global__ void score(const half *data, const float *query, const int4 *meta,
                                int stride, float *distance, const unsigned *mask, int words, int nq) {
    // Each warp scans a full original vector and only evaluates requesting queries.
    int4 list = meta[blockIdx.y]; // source start, size, requesting-query mask, staging offset
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= list.y) return;
    int loc = list.w + row;
    for (int q=0; q<nq; ++q) {
        if (!(mask[blockIdx.y*words+(q>>5)] & (1u<<(q&31)))) continue;
        float sum = 0;
        for (int col=lane; col<512; col+=32) {
            float delta = __half2float(data[loc*512+col])-query[q*512+col];
            sum = fmaf(delta,delta,sum);
        }
        for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffff,sum,d);
        if (!lane) distance[q*stride+loc] = sum;
    }
}

// K-way reduction across 32 sorted per-lane lists. Ties break by corpus ID.
extern "C" __global__ void top10(const float *score, const int *id, const int4 *meta,
                                int stride, int nlist, int out_start, int output_stride,
                                bool final, float *out_d, int *out_id, const unsigned *mask, int words) {
    int list = blockIdx.x, q = blockIdx.y, lane = threadIdx.x;
    int4 info = final ? make_int4(0,nlist*10,15,0) : meta[list];
    float vals[10]; int ids[10];
    #pragma unroll
    for (int k=0; k<10; ++k) { vals[k]=__int_as_float(0x7f800000); ids[k]=2147483647; }
    if (final || (mask[list*words+(q>>5)] & (1u<<(q&31)))) {
        for (int pos=lane; pos<info.y; pos+=32) {
            float v=score[q*stride+info.w+pos];
            int i=id[(final ? q*stride : info.x)+pos];
            if (v>vals[9] || (v==vals[9] && i>=ids[9])) continue;
            #pragma unroll
            for(int k=0;k<10;++k) if(v<vals[k] || (v==vals[k] && i<ids[k])) {
                float old=vals[k]; int oldid=ids[k]; vals[k]=v; ids[k]=i; v=old; i=oldid;
            }
        }
    }
    int ix=0;
    for (int k=0; k<10; ++k) {
        float v=ix<10 ? vals[ix] : __int_as_float(0x7f800000);
        int i=ix<10 ? ids[ix] : 2147483647;
        for(int d=16;d;d>>=1){
            float other=__shfl_xor_sync(0xffffffff,v,d);
            int oid=__shfl_xor_sync(0xffffffff,i,d);
            if(other<v || (other==v && oid<i)){ v=other;i=oid; }
        }
        if(!lane){ int dest=q*output_stride+(out_start+list)*10+k; out_d[dest]=v; out_id[dest]=i; }
        if(ix<10 && ids[ix]==i && vals[ix]==v) ++ix;
    }
}
