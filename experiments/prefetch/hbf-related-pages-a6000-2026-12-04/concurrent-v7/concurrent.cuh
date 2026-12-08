// Snapshot proposal selection, then union: no race-dependent candidate refill.
__global__ void propose(Dev a,U*out,int extra){
 int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(i>=a.s->ndemand)return;U v=a.dir[(size_t)a.pages[i]*32+l];
 bool ok=v!=0xffffffff&&a.seen[v]!=(U)a.s->epoch;
 unsigned mask=__ballot_sync(0xffffffff,ok);int rank=__popc(mask&((1u<<l)-1));
 if(l<extra)out[i*extra+l]=0xffffffff;__syncwarp();
 if(ok&&rank<extra)out[i*extra+rank]=v;
}
__global__ void union_prefetch(Dev a,const U*out,int extra){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->ndemand*extra)return;
 U p=out[i];if(p!=0xffffffff&&atomicExch(a.seen+p,U(a.s->epoch))!=(U)a.s->epoch){int at=atomicAdd(&a.s->npage,1);if(at<MAXP)a.pages[at]=p;else atomicExch(&a.s->error,7);}
}
__global__ void tag_pad(Dev a,int cap){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<cap)a.pages[i]=i<a.s->npage?(a.pages[i]|(i>=a.s->ndemand?0x80000000u:0)):0xffffffffu;}
__global__ void untag(Dev a,const U*sorted){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<a.s->npage)a.pages[i]=sorted[i]&0x7fffffffu;}
struct Enrich {
 Dev a;U *proposals,*sorted;void*tmp;size_t bytes;int extra,cap;
 Enrich(Dev d,int k):a(d),extra(k){cap=4096;while(cap<4096*(k+1))cap*=2;proposals=alloc<U>(16384);sorted=alloc<U>(cap);bytes=0;CK(cub::DeviceRadixSort::SortKeys(nullptr,bytes,a.pages,sorted,cap));CK(cudaMalloc(&tmp,bytes));}
 void emit(cudaStream_t st){set_demand<<<1,1,0,st>>>(a);if(extra){propose<<<1024,128,0,st>>>(a,proposals,extra);union_prefetch<<<128,128,0,st>>>(a,proposals,extra);}tag_pad<<<(cap+255)/256,256,0,st>>>(a,cap);CK(cub::DeviceRadixSort::SortKeys(tmp,bytes,a.pages,sorted,cap,0,32,st));untag<<<(cap+255)/256,256,0,st>>>(a,sorted);}
};
struct NextRound {
 cudaGraph_t g;cudaGraphExec_t e;
 NextRound(Dev a,Enrich*en,cudaStream_t st){CK(cudaGraphCreate(&g,0));CK(cudaGraphConditionalHandleCreate(&a.gate,g,0,0));
 CK(cudaStreamBeginCaptureToGraph(st,g,nullptr,nullptr,0,cudaStreamCaptureModeGlobal));prepare<<<1,256,0,st>>>(a);cudaGraph_t captured;CK(cudaStreamEndCapture(st,&captured));
 cudaGraphNode_t dep;size_t n=1;CK(cudaGraphGetNodes(g,&dep,&n));if(n!=1)throw runtime_error("prepare nodes");cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=a.gate;p.conditional.type=cudaGraphCondTypeIf;p.conditional.size=1;cudaGraphNode_t node;CK(cudaGraphAddNode(&node,g,&dep,1,&p));auto inner=p.conditional.phGraph_out[0];
 CK(cudaStreamBeginCaptureToGraph(st,inner,nullptr,nullptr,0,cudaStreamCaptureModeGlobal));demand<<<32,128,0,st>>>(a);en->emit(st);CK(cudaStreamEndCapture(st,&captured));CK(cudaGraphInstantiate(&e,g,0,0,0));CK(cudaGraphUpload(e,st));CK(cudaStreamSynchronize(st));}
 void launch(cudaStream_t st){CK(cudaGraphLaunch(e,st));}
};
constexpr int NBANK=512, BLOCKS=MAXP/128;
struct IO {U*counts,*prefix,*local;unsigned long long*deadlines,*stamp,*observed;};
__device__ unsigned long long global_ns(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__global__ void issue_all(IO io){if(!threadIdx.x)*io.stamp=global_ns();}
// All requests in a round are admitted together (queue capacity MAXP).
// Stable order between 128-page blocks; arbitrary legal order within each block.
__global__ void bank_local(Dev a,IO io){
 __shared__ U hist[NBANK];int t=threadIdx.x,i=blockIdx.x*128+t;
 for(int b=t;b<NBANK;b+=128)hist[b]=0;__syncthreads();
 if(i<a.s->npage)io.local[i]=atomicAdd(hist+a.pages[i]%NBANK,1);__syncthreads();
 for(int b=t;b<NBANK;b+=128)io.counts[b*BLOCKS+blockIdx.x]=hist[b];
}
__global__ void bank_prefix(IO io){using Scan=cub::BlockScan<U,BLOCKS>;__shared__ typename Scan::TempStorage temp;U x=io.counts[blockIdx.x*BLOCKS+threadIdx.x],prefix;Scan(temp).ExclusiveSum(x,prefix);io.prefix[blockIdx.x*BLOCKS+threadIdx.x]=prefix;}
__global__ void finish_deadlines(Dev a,IO io,int mode){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->npage)return;
 if(mode==1)io.deadlines[i]=20000ull+(unsigned long long)((i+1)*4096.0/3000.0);
 else {U bank=a.pages[i]%NBANK,rank=io.prefix[bank*BLOCKS+i/128]+io.local[i];io.deadlines[i]=(rank+1)*20000ull+(unsigned long long)((bank+1)*4096.0/3000.0);}
}
// One waiting CTA per transfer tile, never one spinning CTA per outstanding page.
__global__ void wait_ready(Dev a,IO io,int offset,int count,int index){
 using Reduce=cub::BlockReduce<unsigned long long,128>;__shared__ typename Reduce::TempStorage temp;
 unsigned long long x=0;for(int i=offset+threadIdx.x;i<min(offset+count,a.s->npage);i+=128)x=max(x,io.deadlines[i]);
 auto deadline=Reduce(temp).Reduce(x,cub::Max());if(!threadIdx.x){while(global_ns()<*io.stamp+deadline){}io.observed[index]=global_ns()-*io.stamp;}
}
struct FullPayload {
 Graph*g;IO io;int tile,count;bool prof;vector<cudaEvent_t>ready,done,ds,de,cs,ce;cudaEvent_t fork;
 FullPayload(Dev a,int cap,int chunk,int mode,bool pro,IO memory,cudaStream_t st,cudaStream_t rs):io(memory),tile(chunk?chunk:cap),prof(pro){count=(cap+tile-1)/tile;
 ready.resize(count);done.resize(count);ds.resize(count);de.resize(count);cs.resize(count);ce.resize(count);
 for(int j=0;j<count;j++){CK(cudaEventCreateWithFlags(&ready[j],cudaEventDisableTiming));CK(cudaEventCreateWithFlags(&done[j],cudaEventDisableTiming));if(pro)for(auto p:{&ds[j],&de[j],&cs[j],&ce[j]})CK(cudaEventCreate(p));}CK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
 g=new Graph([&]{if(chunk){CK(cudaEventRecord(fork,st));CK(cudaStreamWaitEvent(rs,fork));}auto rd=chunk?rs:st;
 if(mode){issue_all<<<1,1,0,rd>>>(io);if(mode==2){bank_local<<<BLOCKS,128,0,rd>>>(a,io);bank_prefix<<<NBANK,BLOCKS,0,rd>>>(io);}finish_deadlines<<<MAXP/128,128,0,rd>>>(a,io,mode);}
 for(int j=0;j<count;j++){if(chunk&&j>=2)CK(cudaStreamWaitEvent(rd,done[j-2]));if(mode)wait_ready<<<1,128,0,rd>>>(a,io,j*tile,tile,j);
 gather<<<tile,256,0,rd>>>(a,j*tile,tile);if(chunk){CK(cudaEventRecord(ready[j],rd));CK(cudaStreamWaitEvent(st,ready[j]));}
 if(pro){CK(cudaEventRecordWithFlags(cs[j],st,cudaEventRecordExternal));CK(cudaEventRecordWithFlags(ds[j],st,cudaEventRecordExternal));}
 score_pages<<<max(4,(tile*3*32+127)/128),128,0,st>>>(a,j*tile,tile);if(pro)CK(cudaEventRecordWithFlags(de[j],st,cudaEventRecordExternal));merge_front<<<1,128,0,st>>>(a,j*tile,tile);if(pro)CK(cudaEventRecordWithFlags(ce[j],st,cudaEventRecordExternal));if(chunk)CK(cudaEventRecord(done[j],st));}
 advance<<<1,1,0,st>>>(a);},st);
 }
 void launch(cudaStream_t st){g->launch(st);}
};
