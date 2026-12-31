// Eight disjoint 64-D norms. A warp loads each band with coalesced reads,
// then one thread per band accumulates in the same order as the CPU audit.
extern "C" __global__ void band_norms(const int4* meta,const unsigned* ranks,
       const half* heads,const float* q,float* result){
    int l=blockIdx.x,t=threadIdx.x; int4 m=meta[l];
    if(!m.y)return;
    const half* h=heads+size_t(ranks[m.x])*512;
    __shared__ float diff[8][65];
    for(int i=t;i<512;i+=blockDim.x)diff[i/64][i%64]=q[512*m.z+i]-__half2float(h[i]);
    __syncthreads();
    if(t<8){
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<64;i++)sum=fmaf(diff[t][i],diff[t][i],sum);
        result[l*8+t]=sqrtf(sum);
    }
}
extern "C" __global__ void prune_blocks(const int4* meta,const unsigned* rank,
        const int4* idx,const unsigned short* local,const half2* range,
        const uint4* boxes,const int* pos,const int* slot,const float* pivot,
        const float* qnorm,const Key* seed,int4* out,int* packed,unsigned* masks){
    const int l=blockIdx.x,t=threadIdx.x;int4 m=meta[l];
    if(!m.y){if(!t)out[l]=make_int4(0,0,0,0);return;}
    int4 plan=idx[rank[m.x]];
    __shared__ unsigned char flag[4096];
    __shared__ float norm[8],center,threshold;
    __shared__ int base,scan[32];
    if(!t){
        threshold=__uint_as_float(unsigned(seed[m.z*K+K-1]>>32))+.0001f;
        center=sqrtf(pivot[m.x]);base=0;
    }
    if(t<8)norm[t]=qnorm[l*8+t];
    __syncthreads();
    for(int i=t;i<plan.y;i+=blockDim.x){
        float2 r=__half22float2(range[plan.x+i]);
        float radial=fmaxf(0.f,fmaxf(r.x-center,center-r.y)-.003f);
        uint4 v=boxes[plan.x+i];
        float lb=0.f;
        #pragma unroll
        for(int k=0;k<8;k++){
            unsigned lo=((k<4?v.x:v.y)>>(8*(k&3)))&255;
            unsigned hi=((k<4?v.z:v.w)>>(8*(k&3)))&255;
            float u=hi==255?4.f:(hi+1)*0.00390625f;
            float a=fmaxf(0.f,fmaxf(lo*0.00390625f-norm[k],norm[k]-u)-.0001f);
            lb=fmaf(a,a,lb);
        }
        flag[i]=!(fmaxf(lb,radial*radial)>threshold);
    }
    __syncthreads();
    // A decision applies to every position from this list in this aligned block.
    for(int a=0;a<m.y;a+=blockDim.x){
        int k=a+t,keep=0,p=0;
        if(k<m.y){
            keep=flag[local[plan.z+k]];
            if(keep){p=pos[m.w+k];atomicOr(masks+slot[p>>2],1u<<(p&3));}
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
