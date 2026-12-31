// Each warp handles one 512-D vector. Lane l owns dimensions l + 32*i.
// Transpose bit b of x[i] to bit i of x[b]. The operation is self-inverse.
__device__ __forceinline__ void transpose16(unsigned (&x)[16]){
    #pragma unroll
    for(int j=1;j<16;j*=2){
        const unsigned m = j==1 ? 0x5555 : j==2 ? 0x3333 : j==4 ? 0x0f0f : 0x00ff;
        #pragma unroll
        for(int i=0;i<16;i++)if(!(i&j)){
            unsigned u=((x[i]>>j)^x[i+j])&m;
            x[i]^=u<<j;
            x[i+j]^=u;
        }
    }
}
// Offset in uint16 words. Page layout = 4 prefixes, then 4 suffixes.
// Planes are most significant first. Each plane is a 64-byte transfer unit.
__device__ __forceinline__ int word(int row,int plane,int bits){
    return 32*(plane<bits ? row*bits+plane : 4*bits+row*(16-bits)+(plane-bits))+(threadIdx.x&31);
}
// Untimed build-time fixture: one CTA owns a page. All words are loaded before
// in-place rearrangement. The previous layout can be plain FP16 or a bit split.
extern "C" __global__ void repack(unsigned short* data,int oldbits,int newbits){
    int r=threadIdx.x>>5,l=threadIdx.x&31;
    unsigned short* a=data+size_t(blockIdx.x)*2048;
    unsigned x[16];
    #pragma unroll
    for(int i=0;i<16;i++)x[i]=a[oldbits ? word(r,15-i,oldbits) : r*512+32*i+l];
    __syncthreads();
    if(!oldbits!=!newbits)transpose16(x);
    #pragma unroll
    for(int i=0;i<16;i++)a[newbits ? word(r,15-i,newbits) : r*512+32*i+l]=x[i];
}

__device__ __forceinline__ void decode(const unsigned short* a,int r,int bits,
                                        bool prefix,unsigned (&x)[16]){
    #pragma unroll
    for(int i=0;i<16;i++){
        // This branch is uniform across the warp. Never read a missing suffix.
        x[15-i]=prefix && i>=bits ? 0u : a[word(r,i,bits)];
    }
    transpose16(x);
}
// Same fmaf accumulation and reduction order as sqdist in spann30_query.cu.
// Called only after all live suffixes have arrived.
__device__ __forceinline__ float packed_dist(const unsigned short* a,int r,int bits,const float* q){
    unsigned x[16];
    decode(a,r,bits,false,x);
    float sum=0.f;
    #pragma unroll
    for(int i=0;i<16;i++){
        float v=__half2float(__ushort_as_half(x[i]))-q[32*i+(threadIdx.x&31)];
        sum=fmaf(v,v,sum);
    }
    #pragma unroll
    for(int i=16;i;i>>=1)sum+=__shfl_down_sync(~0u,sum,i);
    return sum;
}
// For each non-negative magnitude in the retained half interval, clamp the
// sign-adjusted query to that interval. All dimensions are independent.
// A physical vector can have multiple query/list references. OR only survivors.
extern "C" __global__ void test_prefix(const unsigned short* data,const int4* meta,
        const int* ends,int nlists,const int* pos,const int* slot,const float* query,
        const Key* seed,int bits,unsigned char* keep,unsigned* mask){
    int t=threadIdx.x,tile=blockIdx.x;
    __shared__ int which;
    if(!t){
        int a=0,b=nlists;
        while(a<b){
            int mid=(a+b)/2;
            if(ends[mid]<=tile)a=mid+1;else b=mid;
        }
        which=a;
    }
    __syncthreads();
    const int4 m=meta[which];
    float tau=__uint_as_float(unsigned(seed[m.z*K+K-1]>>32));
    unsigned tail=(1u<<(16-bits))-1;
    int start=(tile-(which?ends[which-1]:0))*TILE;
    const float* q=query+512*m.z;
    for(int j=t/32;j<TILE;j+=blockDim.x/32){
        int k=start+j;
        if(k>=m.y)break;
        int p=pos[m.w+k],s=slot[p>>2]-m.x;
        unsigned x[16];
        decode(data+size_t(s)*2048,p&3,bits,true,x);
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<16;i++){
            unsigned mag=x[i]&0x7fffu;
            float low=__half2float(__ushort_as_half(mag));
            float high=__half2float(__ushort_as_half(min(mag|tail,0x7bffu)));
            float val=q[i*32+(t&31)];
            if(x[i]&0x8000u)val=-val;
            float v=fmaxf(0.f,fmaxf(low-val,val-high));
            sum=fmaf(v,v,sum);
        }
        #pragma unroll
        for(int i=16;i;i>>=1)sum+=__shfl_down_sync(~0u,sum,i);
        if(!(t&31)){
            bool live=!(sum>tau*1.0001f+1.e-7f);
            keep[which*4096+k]=live;
            if(live)atomicOr(mask+s,1u<<(p&3));
        }
    }
}
// Stable list-local compaction preserves duplicate references across lists.
extern "C" __global__ void pack_prefix(const int4* meta,const int* pos,
        const unsigned char* keep,int4* out,int* packed){
    int l=blockIdx.x,t=threadIdx.x;int4 m=meta[l];
    __shared__ int base,scan[32];
    if(!t)base=0;
    __syncthreads();
    for(int a=0;a<m.y;a+=blockDim.x){
        int k=a+t,live=k<m.y && keep[l*4096+k];
        int end=layout_exclusive(live,scan)+live+base;
        if(live)packed[l*4096+end-1]=pos[m.w+k];
        __syncthreads();
        if(t==blockDim.x-1)base=end;
        __syncthreads();
    }
    if(!t)out[l]=make_int4(m.x,base,m.z,l*4096);
}
// Second command describes one contiguous suffix span in units of 64 B.
extern "C" __global__ void emit_suffix(const int* pages,const unsigned* masks,
        const int* sums,int begin,int bits,int4* sq){
    __shared__ int scratch[32];
    int i=blockIdx.x*512+threadIdx.x;
    unsigned m=masks[i];
    int offset=sums[blockIdx.x]+layout_exclusive(int(m!=0),scratch);
    if(m){
        int first=__ffs(m)-1,width=32-__clz(m)-first;
        sq[offset]=make_int4(pages[i],begin+i,4*bits+first*(16-bits),width*(16-bits));
    }
}
