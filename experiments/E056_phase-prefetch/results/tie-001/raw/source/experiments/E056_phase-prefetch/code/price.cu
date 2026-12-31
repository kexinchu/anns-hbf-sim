// One leader over an already-readable snapshot per bell. No future GPU labels.
// All three variants read the same state and write a reservation time.
using U=unsigned long long;
__device__ __forceinline__ U stamp(){
    U u;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(u) :: "memory");return u;
}
template<int mode> __device__ void run(const uint4* in,const U* arrivals,U* out,U* mark,int n) {
    if(threadIdx.x)return;
    U prev=0;
    U a=stamp();
    for(int i=0;i<n;i++){
        uint4 ctx=in[i]; U now=arrivals[i];
        // Keep all four fields alive even in the constant-rate control.
        asm volatile(""::"r"(ctx.x),"r"(ctx.y),"r"(ctx.z),"r"(ctx.w));
        unsigned gap=3000u;
        if constexpr(mode==1) gap=ctx.x ? 7200u:3000u;
        if constexpr(mode==2) gap=(ctx.x && ctx.z && ctx.y*100u>=ctx.z*75u)?7200u:3000u;
        prev=max(prev,now)+gap*ctx.w;out[i]=prev;
    }
    U b=stamp();
    mark[0]=a;mark[1]=b;
}
#define ENTRY(name,mode) extern "C" __global__ void name(const uint4* a,const U* b,U* c,U* d,int n){run<mode>(a,b,c,d,n);}
ENTRY(control,0)
ENTRY(phase,1)
ENTRY(guard,2)
