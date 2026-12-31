// One 64-bit query set per requested row. Joining list duplicates changes
// predicate work only. The score lists below still include every surviving ref.
using Owners = unsigned long long;
extern "C" __global__ void make_owners(const int4* meta,const int* pos,
        const int* slot,Owners* owners){
    int4 m=meta[blockIdx.x];
    for(int r=threadIdx.x;r<m.y;r+=blockDim.x){
        int p=pos[m.w+r];
        atomicOr(owners+slot[p>>2]*4+(p&3),1ull<<m.z);
    }
}
extern "C" __global__ void fold_owners(const Owners* owners,const int* n,unsigned* masks){
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if(s>=*n)return;
    unsigned m=0;
    #pragma unroll
    for(int r=0;r<4;r++)m|=unsigned(owners[4*s+r]!=0)<<r;
    masks[s]=m;
}
__device__ __forceinline__ bool exclude(float s,float err,float tau){
    float d=fmaxf(0.f,sqrtf(s)-err-.0001f);
    return d*d>(tau+.0001f)*1.0001f;
}
// Each warp fetches one physical synopsis into registers before walking the
// union of consumers. Four subwarps retain independent row membership.
template<bool fine>
__device__ __forceinline__ void page_test(const int* pages,const int* n,
        const unsigned* data,const float* pq,const Key* seed,Owners* owners,
        unsigned* masks,int ordinary){
    const int s=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(s>=*n)return;
    const int lane=threadIdx.x&31,r=lane>>3,u=lane&7;
    const int page=pages[s];
    Owners x=lane<4?owners[4*s+lane]:0;
    Owners keep=__shfl_sync(~0u,x,r),un=0;
    #pragma unroll
    for(int a=0;a<4;a++)un|=__shfl_sync(~0u,x,a);
    float lo[3],hi[3],scale=0.f,err=0.f;
    unsigned a=0,b=0;
    if(fine){
        const unsigned* src=data+(size_t(page)*4+r)*14;
        a=src[u];b=u<6?src[u+8]:0;
        scale=__uint_as_float(__shfl_sync(~0u,b,4,8));
        err=__uint_as_float(__shfl_sync(~0u,b,5,8));
    }else{
        const signed char* src=reinterpret_cast<const signed char*>(data)+size_t(page)*192;
        #pragma unroll
        for(int i=0;i<3;i++){
            int l=src[i*32+lane],h=src[96+i*32+lane];
            lo[i]=l==-128?-2.f:l/256.f;
            hi[i]=h==127?2.f:(h+1)/256.f;
        }
    }
    while(un){
        int qi=__ffsll(un)-1;un&=un-1;
        float tau=__uint_as_float(unsigned(seed[qi*K+K-1]>>32));
        if(ordinary && tau==0.f)continue;
        const float* q=pq+qi*96;
        float d=0.f;
        if(fine){
            #pragma unroll
            for(int i=0;i<12;i++){
                unsigned word=__shfl_sync(~0u,i<8?a:b,i&7,8);
                float diff=fmaf(-scale,float(int((word>>(4*u))&15)-8),q[i*8+u]);
                d=fmaf(diff,diff,d);
            }
            #pragma unroll
            for(int i=4;i;i>>=1)d+=__shfl_down_sync(~0u,d,i,8);
            d=__shfl_sync(~0u,d,0,8);
        }else{
            #pragma unroll
            for(int i=0;i<3;i++){
                float v=q[32*i+lane],diff=fmaxf(0.f,fmaxf(lo[i]-v,v-hi[i]));
                d=fmaf(diff,diff,d);
            }
            #pragma unroll
            for(int i=16;i;i>>=1)d+=__shfl_down_sync(~0u,d,i);
            d=__shfl_sync(~0u,d,0);
        }
        if(exclude(d,err,tau))keep&=~(1ull<<qi);
    }
    if(!u)owners[4*s+r]=keep;
    unsigned live=__ballot_sync(~0u,keep!=0);
    if(!lane)masks[s]=(live&1)|((live>>7)&2)|((live>>14)&4)|((live>>21)&8);
}
#define TEST_PAGE(name,fine) extern "C" __global__ void name(const int* p,const int* n, \
    const unsigned* data,const float* pq,const Key* seed,Owners* owners,unsigned* masks,int only){ \
    page_test<fine>(p,n,data,pq,seed,owners,masks,only); }
TEST_PAGE(test_box,false)
TEST_PAGE(test_fine,true)
extern "C" __global__ void filter_lists(const int4* meta,const int* pos,const int* slot,
        const Owners* owners,int4* out,int* packed){
    int l=blockIdx.x,t=threadIdx.x;int4 m=meta[l];
    __shared__ int base,scan[32];
    if(!t)base=0;
    __syncthreads();
    for(int a=0;a<m.y;a+=blockDim.x){
        int k=a+t,keep=0,p=0;
        if(k<m.y){
            p=pos[m.w+k];
            keep=(owners[slot[p>>2]*4+(p&3)]>>m.z)&1;
        }
        int end=layout_exclusive(keep,scan)+keep+base;
        if(keep)packed[l*4096+end-1]=p;
        __syncthreads();
        if(t==blockDim.x-1)base=end;
        __syncthreads();
    }
    if(!t)out[l]=make_int4(0,base,m.z,l*4096);
}
// Audit the actual post-split score lists independently of the submitted masks.
extern "C" __global__ void audit_refs(const int4* seg,const int* pos,const int* slot,
        unsigned* check,unsigned* refs,int* bad){
    int4 m=seg[blockIdx.x];
    for(int i=threadIdx.x;i<m.y;i+=blockDim.x){
        int p=pos[m.w+i],s=slot[p>>2];
        if(s<m.x||s>=m.x+SLAB||(i&&p<=pos[m.w+i-1]))atomicAdd(bad,1);
        atomicAdd(refs+s,1u);
        atomicOr(check+s,1u<<(p&3));
    }
}
