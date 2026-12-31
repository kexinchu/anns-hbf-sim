
// Fixture only. The caller sends each selected list exactly once.
extern "C" __global__ void stage_aligned(const unsigned char* image,const int4* meta,
                                        const int* target,unsigned char* aligned) {
    int i=blockIdx.x;
    const int4 m=meta[i];
    auto src=(const unsigned*)(image+size_t(m.x)*4096);
    auto dst=(unsigned*)(aligned+size_t(target[i])*4096);
    for(int j=threadIdx.x;j<m.y*256;j+=blockDim.x)
        dst[j]=src[j+(j>>8)+1];
}

extern "C" __global__ void aligned_top(const unsigned char* image, const float* q,
        const int4* list, const int* ends,int nlists,Key* result,const int* ids) {
    int t=threadIdx.x, tile=blockIdx.x;
    __shared__ int which;
    __shared__ Key scores[TILE];
    if(t==0) {
        int lo=0,hi=nlists;
        while(lo<hi){int mid=(lo+hi)/2; if(ends[mid]<=tile) lo=mid+1; else hi=mid;}
        which=lo;
    }
    __syncthreads();
    const int4 m=list[which]; // page slot, record count, query, candidate ordinal
    int begin=(tile-(which ? ends[which-1] : 0))*TILE;
    const unsigned char* base=image+size_t(m.x)*4096;
    for(int row=t/32;row<TILE;row+=blockDim.x/32) {
        if(begin+row<m.y) {
            const unsigned char* record=base+size_t(begin+row)*1024;
            float d=sqdist((const half*)record,q+m.z*512);
            if(t%32==0) scores[row]=key(d,ids[m.w+begin+row]);
        } else if(t%32==0) scores[row]=EMPTY;
    }
    __syncthreads();
    for(int width=2;width<=TILE;width*=2)
        for(int stride=width/2;stride;stride/=2) {
            if(t<TILE){int j=t^stride;
                if(j>t && ((scores[t]>scores[j])==((t&width)==0))){
                    Key v=scores[t];scores[t]=scores[j];scores[j]=v;
                }
            }
            __syncthreads();
        }
    if(t<K) result[tile*K+t]=scores[t];
}

