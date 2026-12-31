using U=unsigned long long;
__device__ __forceinline__ U clock_ns(){
  U t; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;
}
template<int mode> __device__ void run(const uint4* x, uint2* out,U* times,int count, unsigned low,unsigned high,unsigned lead) {
    if(threadIdx.x) return;
    unsigned cap = lead;
    U a=clock_ns();
    #pragma unroll 1
    for(int i=0;i<count;i++){
        uint4 v=x[i];
        asm volatile(""::"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w));
        if constexpr(mode==0) cap=low;
        else if(v.x==0u) cap=lead;
        else if(v.x==1u && !v.y) cap=min(lead,8u);
        else if(v.x==2u) cap=(mode==2 && !v.y)?high:low;
        out[i]=make_uint2(cap,min(v.w,cap+v.z));
    }
    U b=clock_ns();times[0]=a;times[1]=b;
}
#define TEST(label,m) extern "C" __global__ void label(const uint4* x,uint2* y,U* t,int n,unsigned lo,unsigned hi,unsigned lead){run<m>(x,y,t,n,lo,hi,lead);}
TEST(fixed,0)
TEST(phase,1)
TEST(water,2)
