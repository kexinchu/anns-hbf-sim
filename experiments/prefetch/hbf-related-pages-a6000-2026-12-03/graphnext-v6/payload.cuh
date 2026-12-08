// Synthetic read-latency injection. This is not a physical HBF controller.
__device__ unsigned long long gpu_ns(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__global__ void start_reads(unsigned long long*t){if(!threadIdx.x)*t=gpu_ns();}
__global__ void delayed_gather(Dev a,int offset,int length,const unsigned long long*t,int latency_ns,unsigned long long*arrivals){
 int j=blockIdx.x,at=offset+j;if(j>=length||at>=a.s->npage)return;
 U p=a.pages[at];int preceding=0;for(int k=0;k<at;k++)preceding+=(a.pages[k]%512==p%512);
 unsigned long long ready=*t+(unsigned long long)(preceding+1)*latency_ns+(unsigned long long)((at+1)*4096.0/3000.0);
 if(!threadIdx.x){while(gpu_ns()<ready){}arrivals[at]=gpu_ns()-*t;}__syncthreads();
 int slot=a.s->ncache+at;if(!threadIdx.x)a.slot[p]=slot;
 for(int k=threadIdx.x;k<1024;k+=256)((U*)(a.cache+(size_t)slot*4096))[k]=((U*)(a.backing+(size_t)p*4096))[k];
}
struct CapPayload {
 Graph*g;cudaEvent_t gs[2],ge[2],ds[2],de[2],cs[2],ce[2],ready[2],done[2],fork;int parts,sz[2];unsigned long long*arrivals;
 CapPayload(Dev a,int n,bool overlap,bool prof,cudaStream_t st,cudaStream_t rs,int latency_ns=0){parts=overlap&&n>1?2:1;sz[0]=parts==2?1:n;sz[1]=n-1;auto stamp=alloc<unsigned long long>(1);arrivals=alloc<unsigned long long>(5);
 for(int j=0;j<2;j++){for(auto e:{&gs[j],&ge[j],&ds[j],&de[j],&cs[j],&ce[j]})CK(cudaEventCreate(e));CK(cudaEventCreateWithFlags(&ready[j],cudaEventDisableTiming));CK(cudaEventCreateWithFlags(&done[j],cudaEventDisableTiming));}CK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
 g=new Graph([&]{int off=0;if(parts==2){CK(cudaEventRecord(fork,st));CK(cudaStreamWaitEvent(rs,fork));}if(latency_ns)start_reads<<<1,1,0,parts==2?rs:st>>>(stamp);
  for(int j=0;j<parts;j++){auto r=parts==2?rs:st;
   if(prof)CK(cudaEventRecordWithFlags(gs[j],r,cudaEventRecordExternal));if(latency_ns)delayed_gather<<<sz[j],256,0,r>>>(a,off,sz[j],stamp,latency_ns,arrivals);else gather<<<sz[j],256,0,r>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(ge[j],r,cudaEventRecordExternal));
   if(parts==2){CK(cudaEventRecord(ready[j],r));CK(cudaStreamWaitEvent(st,ready[j]));}
   if(prof){CK(cudaEventRecordWithFlags(cs[j],st,cudaEventRecordExternal));CK(cudaEventRecordWithFlags(ds[j],st,cudaEventRecordExternal));}
   score_pages<<<max(4,(sz[j]*3*32+127)/128),128,0,st>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(de[j],st,cudaEventRecordExternal));
   merge_front<<<1,128,0,st>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(ce[j],st,cudaEventRecordExternal));off+=sz[j];
  }advance<<<1,1,0,st>>>(a);
 },st);
 }
};
