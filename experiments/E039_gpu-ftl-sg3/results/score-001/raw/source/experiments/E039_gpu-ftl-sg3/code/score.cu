// Plain 93/38 ownership, with the E036 guarded FP16 filter and FP32 ordered keys.
#include <cuda_fp16.h>
using U=unsigned long long;
extern "C" __global__ void flags(const int* rank,U* masks) {
    int q=blockIdx.x, i=threadIdx.x;
    if(i<93) atomicOr(masks+rank[q*224+i],1ull<<q);
    if(i<38) atomicOr(masks+111727+rank[q*224+i],1ull<<q);
}
extern "C" __global__ void owners(const uint4* cmd,const int* heads,const int* rows,const U* masks,
                                  int n,unsigned* ids,U* owner) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    uint4 c=cmd[i];
    unsigned page=(c.x/64)*16+(c.z&15), dst=c.y%524288;
    U m=masks[heads[page]];
    for(int l=0;l<4;++l) {
        int id=rows[page*4+l];
        ids[4*dst+l]=id;
        owner[4*dst+l]=id<0?0ull:m;
    }
}
__device__ float reduce(float f){for(int i=16;i;i>>=1)f+=__shfl_down_sync(~0u,f,i);return f;}
__device__ U key(float f,unsigned id){return (U(__float_as_uint(f))<<32)|id;}
__device__ __forceinline__ U atomic_threshold(const U* p){
    U v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;
}
__device__ void insert(U* a,U v){
    for(int k=0;k<10;k++){
        if(v>=atomic_threshold(a+9))return;
        U old=atomicMin(a+k,v);
        if(old==v)return;
        v=max(old,v);
    }
}
template<int guard> __device__ void linear(const U* own,const unsigned* ids,const half* data,const float* query,
 const half2* qh,int begin,int end,U* top){
 int lane=threadIdx.x&31,r=begin+(blockIdx.x*blockDim.x+threadIdx.x)/32;if(r>=end)return;
 U owners=own[r];int addr=r;
#ifdef HOT
 addr&=1023;
#endif
 const half* row=data+size_t(addr)*512;
 while(owners){int q=__ffsll(owners)-1;owners&=owners-1;U* dst=top+q*10;
  if constexpr(guard){
   const uint4* vx=reinterpret_cast<const uint4*>(row);
   const uint4* vy=reinterpret_cast<const uint4*>(qh+q*256);
   uint4 xx[2]={vx[lane],vx[lane+32]},yy[2]={vy[lane],vy[lane+32]};
   half2 a=__float2half2_rn(0),b=a;
   #pragma unroll
   for(int j=0;j<4;j++){
    half2 d=__hsub2(reinterpret_cast<const half2*>(xx)[j],reinterpret_cast<const half2*>(yy)[j]);
    half2 e=__hsub2(reinterpret_cast<const half2*>(xx)[j+4],reinterpret_cast<const half2*>(yy)[j+4]);
    a=__hfma2(d,d,a);b=__hfma2(e,e,b);
   }
   float2 av=__half22float2(a),bv=__half22float2(b);
   float sum=reduce((av.x+av.y)+(bv.x+bv.y));unsigned keep=0;
   if(!lane)keep=!(fmaxf(0.f,(sum-.0003f)*.990f)>__uint_as_float(atomic_threshold(dst+9)>>32));
   if(!__shfl_sync(~0u,keep,0))continue;
  }
  float sum=0.f;
  #pragma unroll
  for(int j=lane;j<512;j+=32){float d=__half2float(row[j])-query[q*512+j];sum=fmaf(d,d,sum);}
  sum=reduce(sum);if(!lane)insert(dst,key(sum,ids[r]));
 }
}
#define LINE(NAME,G) extern "C" __global__ void NAME(const U* own,const unsigned* ids,const half* x,const float* q,const half2* f,int a,int b,U* top){linear<G>(own,ids,x,q,f,a,b,top);}
LINE(linear_full,0)
LINE(linear_guard,1)
// Independent return writes in a disjoint slot, for contention measurement only.
extern "C" __global__ void push(uint4* p,int n,int seed) {
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        p[i]=make_uint4(i,seed,i^seed,~i);
}
