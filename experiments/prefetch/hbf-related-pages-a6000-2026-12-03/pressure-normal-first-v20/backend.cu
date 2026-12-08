#define main unused_original_main
#include "base_main.cu"
#undef main
#include "backend.h"
#include <set>
// Snapshot demand/cached seen-set: this kernel must NOT mark extra pages in seen.
// Every anchor independently selects the first k eligible entries. pref_seen only
// deduplicates the resulting union, never changes an anchor's selection.
__global__ void related_per_anchor(Dev a,U*pref_seen){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->ndemand||!a.s->extra)return;
 U anchor=a.pages[i];int selected=0;
 for(int j=0;j<32&&selected<a.s->extra;j++){
  U p=a.dir[(size_t)anchor*32+j];if(p==0xffffffff||a.seen[p]==(U)a.s->epoch)continue;
  ++selected;if(atomicExch(pref_seen+p,U(a.s->epoch))!=(U)a.s->epoch){int at=atomicAdd(&a.s->npage,1);if(at<MAXP)a.pages[at]=p;else atomicExch(&a.s->error,5);}
 }
}
__global__ void mark_extras(Dev a){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.s->ndemand&&i<a.s->npage&&i<MAXP)a.seen[a.pages[i]]=a.s->epoch;}
__global__ void set_batch(Dev a,int n){a.s->npage=n;}
#include "wave_merge.cuh"
#include "policy.cuh"
#include "nonblocking.cuh"
// Uses only freshly completed mandatory scores, old committed top10, and cached source adjacency.
__global__ void fresh_signal(Dev a,const int*offset,K*wavebest,FreshInfo*out){
 __shared__ K vals[128];int t=threadIdx.x;K v=0;
 for(int j=t;j<a.s->npage*3;j+=128)v=max(v,a.keys[128+*offset*3+j]);
 vals[t]=v;__syncthreads();for(int d=64;d;d/=2){if(t<d)vals[t]=max(vals[t],vals[t+d]);__syncthreads();}
 __shared__ bool fire;__shared__ U source;
 if(!t){if(*offset==0)*wavebest=0;fire=vals[0]>*wavebest&&vals[0]>a.front[9];*wavebest=max(*wavebest,vals[0]);source=U(~vals[0]);out->best=vals[0];out->source=fire?source:0xffffffff;}
 __syncthreads();
 if(t<64){U page=0xffffffff;if(fire){U loc=a.inv[source],sp=loc/3;const U*adj=(const U*)(a.cache+(size_t)a.slot[sp]*4096+(loc%3)*1056+800);U id=adj[t];if(id<N){U dest=a.inv[id]/3;if(a.seen[dest]!=(U)a.s->epoch && atomicExch(a.prefetch_tag+dest,U(a.s->epoch))!=(U)a.s->epoch)page=dest;}}out->pages[t]=page;}
 __threadfence_system();
}
// Fuse the required cache advance with extraction. Empty signals never touch host memory.
__global__ void advance_and_signal(Dev a,const int*offset,K*wavebest,unsigned long long*serial,FreshInfo*out){
 int t=threadIdx.x;if(!t)a.s->ncache+=a.s->npage;
 __shared__ K vals[128];K v=0;for(int j=t;j<a.s->npage*3;j+=128)v=max(v,a.keys[128+*offset*3+j]);
 vals[t]=v;__syncthreads();for(int d=64;d;d/=2){if(t<d)vals[t]=max(vals[t],vals[t+d]);__syncthreads();}
 __shared__ bool fire;__shared__ U source;
 if(!t){if(*offset==0)*wavebest=0;fire=vals[0]>*wavebest&&vals[0]>a.front[9];*wavebest=max(*wavebest,vals[0]);source=U(~vals[0]);}
 __syncthreads();U page=0xffffffff;
 if(fire&&t<64){U loc=a.inv[source];const U*adj=(const U*)(a.cache+(size_t)a.slot[loc/3]*4096+(loc%3)*1056+800);U id=adj[t];if(id<N){U dest=a.inv[id]/3;if(a.seen[dest]!=(U)a.s->epoch&&atomicExch(a.prefetch_tag+dest,U(a.s->epoch))!=(U)a.s->epoch)page=dest;}}
 int nonempty=__syncthreads_or(page!=0xffffffff);
 if(nonempty){if(!t){out->best=vals[0];out->source=source;out->sequence=++*serial;}if(t<64){out->pages[t]=page;__threadfence_system();}}
}
struct Scoring {
 Graph*g,*fast,*batch,*spec,*mixed,*fresh,*fused;cudaEvent_t e[3];
 Scoring(Dev a,int cap,cudaStream_t st,int*offset,K*prefkeys,int*mixed_nd,int*mixed_po,K*wavebest,FreshInfo*fi,FreshInfo*hostfi,unsigned long long*serial){for(auto&x:e)CK(cudaEventCreate(&x));
 auto launch=[=](bool measured,bool materialize){if(materialize)gather<<<cap,256,0,st>>>(a,0,cap);
 if(measured)CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));
 score_wave<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,a.keys,offset);
 if(measured)CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));
 advance<<<1,1,0,st>>>(a);
 if(measured)CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));};
 fresh=new Graph([=]{CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));score_wave<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,a.keys,offset);CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));advance<<<1,1,0,st>>>(a);fresh_signal<<<1,128,0,st>>>(a,offset,wavebest,fi);CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));},st);
 fused=new Graph([=]{CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));score_wave<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,a.keys,offset);CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));advance_and_signal<<<1,128,0,st>>>(a,offset,wavebest,serial,fi);CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));},st);
 g=new Graph([&]{launch(true,true);},st);fast=new Graph([&]{launch(false,true);},st);batch=new Graph([&]{launch(true,false);},st);
 mixed=new Graph([=]{CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));score_mixed<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,offset,prefkeys,mixed_nd,mixed_po);CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));advance<<<1,1,0,st>>>(a);CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));},st);
 spec=new Graph([=]{CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));score_spec<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,prefkeys,offset);CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));advance<<<1,1,0,st>>>(a);CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));},st);}
};
struct Merge {
 Graph*g,*fast,*joined;cudaEvent_t e[2];
 Merge(Dev a,int cap,cudaStream_t st,int*actual,K*s1,K*s2,K*prefkeys,U*prefpages,int*prefn,int*prefoff,bool radix,bool final_faiss=false){for(auto&x:e)CK(cudaEventCreate(&x));
 auto launch=[=](bool measured,bool join){
 if(measured)CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));
 if(join)commit_spec<<<2,128,0,st>>>(a,prefkeys,prefpages,prefn,prefoff);
 if(!radix||(final_faiss&&cap<=4096))wave_faiss<<<1,128,0,st>>>(a.keys,a.front,actual);
 else if(final_faiss){int blocks=(cap+1023)/1024;radix_tile_top128<<<blocks,128,0,st>>>(a.keys,s1,cap,actual);fixed_faiss<<<1,128,0,st>>>(s1,a.front,blocks*128);}
 else{const K*in=a.keys;int n=cap;bool first=true;int turn=0;
  while(true){int blocks=(n+1023)/1024;K*out=blocks==1?a.front:(turn%2?s2:s1);
   radix_tile_top128<<<blocks,128,0,st>>>(in,out,n,first?actual:nullptr);
   if(blocks==1)break;in=out;n=blocks*128;first=false;turn++;}}
 if(measured)CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));};
 g=new Graph([&]{launch(true,false);},st);fast=new Graph([&]{launch(false,false);},st);joined=new Graph([&]{launch(true,true);},st);}
};
__global__ void init_buffered(Dev a,const State*source){
 if(threadIdx.x==0){State s=*source;*a.s=s;a.s->npage=0;a.s->ncache=0;a.s->round=0;a.s->done=0;a.s->error=0;for(int j=0;j<4;j++){U p=a.inv[j*(N/4)]/3;if(a.seen[p]!=(U)s.epoch){a.seen[p]=s.epoch;a.pages[a.s->npage++]=p;}}a.s->ndemand=a.s->npage;}
 for(int i=threadIdx.x;i<512;i+=256)a.front[i]=0;
}
__global__ void pack_states(State**source,State*dest,int n){int i=threadIdx.x;if(i<n)dest[i]=*source[i];}
struct Context{unsigned long long*signal_serial;uint64_t seen_sequence=0;bool last_fused=false;K*wavebest;FreshInfo*fi,*hostfi;Dev a;State*initial_state;Graph*initial[12];U*pref,*prefpages;K*prefkeys;int*prefn,*prefoff,*mixed_nd,*mixed_po;int prefcount=0;vector<U>prefids;int*offset,*actual;K*s1,*s2;cudaStream_t st;State*h;Graph*meta[12];map<int,Scoring*>payload;map<int,Merge*>merges;vector<U>gt;int epoch=0,qi=0,k=0,wave_total=0,wave_seen=0;bool finalized=true,radix=true;};
static Context*c;static bool nonblocking_mode=false;
static vector<Context*> contexts;
static State**state_table;static State*state_pack,*state_host;
static void create_one(bool first){CK(cudaSetDevice(0));c=new Context;
 if(first){c->a=setup();CK(cudaFree(c->a.centers));c->a.centers=nullptr;}
 else{c->a=contexts[0]->a;auto&a=c->a;
 a.s=alloc<State>(1);a.cache=alloc<unsigned char>((size_t)CACHEP*4096);a.seen=alloc<U>(NP);a.slot=alloc<U>(NP);a.expanded=alloc<U>(N);a.pages=alloc<U>(MAXP);a.chosen=alloc<U>(512);a.front=alloc<K>(512);a.keys=alloc<K>(MAXP*3+512);a.votes=alloc<K>(NP);a.vtouch=alloc<U>(MAXV);a.vkeys=alloc<K>(MAXV);a.pkeys=alloc<K>(512);CK(cudaMemset(a.votes,0,NP*8));
 CK(cudaMemset(a.seen,0,NP*4));CK(cudaMemset(a.expanded,0,N*4));}
c->pref=alloc<U>(NP);CK(cudaMemset(c->pref,0,NP*4));c->a.prefetch_tag=c->pref;c->a.prefetch_ref=alloc<U>(NP);c->a.prefetch_round=alloc<U>(NP);CK(cudaMemset(c->a.prefetch_round,0,NP*4));c->prefkeys=alloc<K>(MAXP*3);c->prefpages=alloc<U>(MAXP);c->prefn=alloc<int>(1);c->prefoff=alloc<int>(1);c->mixed_nd=alloc<int>(1);c->mixed_po=alloc<int>(1);c->a.anchor_weight=alloc<U>(NP);CK(cudaMemset(c->a.anchor_weight,0,NP*4));CK(cudaMemset(c->a.prefetch_ref,0,NP*4));CK(cudaStreamCreate(&c->st));CK(cudaMallocHost(&c->h,sizeof(State)));c->gt=load<U>("gt.u32",1760);
 c->signal_serial=alloc<unsigned long long>(1);CK(cudaMemset(c->signal_serial,0,8));c->wavebest=alloc<K>(1);CK(cudaHostAlloc(&c->hostfi,sizeof(FreshInfo),cudaHostAllocMapped));CK(cudaHostGetDevicePointer(&c->fi,c->hostfi,0));c->hostfi->sequence=0;
 c->initial_state=alloc<State>(1);c->offset=alloc<int>(1);c->actual=alloc<int>(1);c->s1=alloc<K>(16384);c->s2=alloc<K>(16384);c->radix=!(getenv("MERGE_IMPL")&&string(getenv("MERGE_IMPL"))=="faiss");
 for(int k=0;k<=11;k++)c->meta[k]=new Graph([=]{prepare<<<1,256,0,c->st>>>(c->a);demand<<<32,128,0,c->st>>>(c->a);set_demand<<<1,1,0,c->st>>>(c->a);enqueue_policy(c->a,c->pref,k,c->st);},c->st);
 for(int k=0;k<=11;k++)c->initial[k]=new Graph([=]{init_buffered<<<1,256,0,c->st>>>(c->a,c->initial_state);enqueue_policy(c->a,c->pref,k,c->st);},c->st);
 for(int cap=4;cap<=MAXP;cap*=2)c->payload[cap]=new Scoring(c->a,cap,c->st,c->offset,c->prefkeys,c->mixed_nd,c->mixed_po,c->wavebest,c->fi,c->hostfi,c->signal_serial);
 map<int,int>policy;ifstream config("merge_policy.cfg");int pc,pm;while(config>>pc>>pm)policy[pc]=pm;
 for(int cap=256;cap<=131072;cap*=2){int mode=policy.count(cap)?policy[cap]:2;
 if(getenv("MERGE_IMPL")){string m=getenv("MERGE_IMPL");mode=m=="faiss"?0:(m=="radix"?1:2);}
 c->merges[cap]=new Merge(c->a,cap,c->st,c->actual,c->s1,c->s2,c->prefkeys,c->prefpages,c->prefn,c->prefoff,mode!=0,mode==2);}
 CK(cudaStreamSynchronize(c->st));}
extern "C" void gpu_create(){if(contexts.empty()){create_one(true);contexts.push_back(c);}c=contexts[0];}
extern "C" void gpu_create_slots(int n){gpu_create();while((int)contexts.size()<n){create_one(false);contexts.push_back(c);}c=contexts[0];
 vector<State*>ptrs;for(auto*x:contexts)ptrs.push_back(x->a.s);state_table=alloc<State*>(ptrs.size());CK(cudaMemcpy(state_table,ptrs.data(),ptrs.size()*sizeof(State*),cudaMemcpyHostToDevice));state_pack=alloc<State>(ptrs.size());CK(cudaMallocHost(&state_host,ptrs.size()*sizeof(State)));}
extern "C" void gpu_use(int slot){c=contexts.at(slot);}
WaveInfo state(double us){CK(cudaMemcpyAsync(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost,c->st));CK(cudaStreamSynchronize(c->st));auto&s=*c->h;if(s.error||s.round>=4096||s.npage>MAXP||s.ncache+s.npage>CACHEP)throw runtime_error("GPU capacity/state error");c->wave_total=s.npage;c->wave_seen=0;c->finalized=!s.npage;return {s.npage,s.ndemand,s.done,s.error,s.round,s.ncache,us};}
extern "C" WaveInfo gpu_begin(int qi,int k){c->qi=qi;c->k=k;State s{};s.qi=qi;s.extra=k;s.beam=128;s.width=64;s.epoch=++c->epoch;if(c->epoch>=(1<<20))throw runtime_error("prefetch epoch overflow");s.nonblocking=nonblocking_mode;c->prefcount=0;c->prefids.clear();auto t=Clock::now();init_query<<<1,256,0,c->st>>>(c->a,s);enqueue_policy(c->a,c->pref,k,c->st);auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" WaveInfo gpu_next(){if(!c->finalized)throw runtime_error("navigation before exact wave merge");auto t=Clock::now();c->meta[c->k]->launch(c->st);auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" void gpu_pages(U*out){CK(cudaMemcpy(out,c->a.pages,c->h->npage*4,cudaMemcpyDeviceToHost));if(getenv("AUDIT_WAVES")){static ofstream log(getenv("AUDIT_WAVES"));log<<"{\"query\":"<<c->qi<<",\"k\":"<<c->k<<",\"round\":"<<c->h->round<<",\"nd\":"<<c->h->ndemand<<",\"pages\":[";for(int i=0;i<c->h->npage;i++)log<<(i?",":"")<<out[i];log<<"]}\n";log.flush();}}
Timing take_impl(const U*pages,int n,bool measured){if(n<1||n>MAXP||c->wave_seen+n>c->wave_total||c->finalized)throw runtime_error("bad GPU batch");if(pages)CK(cudaMemcpyAsync(c->a.pages,pages,n*4,cudaMemcpyHostToDevice,c->st));set_wave_batch<<<1,1,0,c->st>>>(c->a,c->offset,n,c->wave_seen);int cap=4;while(cap<n)cap*=2;auto*p=c->payload.at(cap);c->wave_seen+=n;
 if(!measured){p->fast->launch(c->st);return {};}
 p->g->launch(c->st);CK(cudaEventSynchronize(p->e[2]));return {dtime(p->e[0],p->e[1]),0,dtime(p->e[0],p->e[2])};}
extern "C" Timing gpu_take(const U*pages,int n){return take_impl(pages,n,true);}
Timing finish_impl(bool measured){if(c->finalized||!c->wave_total||c->wave_seen!=c->wave_total)throw runtime_error("incomplete/double wave merge");int n=128+3*c->wave_seen,cap=256;while(cap<n)cap*=2;set_merge_size<<<1,1,0,c->st>>>(c->actual,n);auto*p=c->merges.at(cap);c->finalized=true;
 if(!measured){p->fast->launch(c->st);return {};}
 p->g->launch(c->st);CK(cudaEventSynchronize(p->e[1]));double us=dtime(p->e[0],p->e[1]);return {0,us,us};}
extern "C" Timing gpu_finalize(){return finish_impl(true);}

struct MultiGraph{cudaGraph_t graph;cudaGraphExec_t exec;cudaEvent_t begin,end;vector<cudaEvent_t>done;};
static map<string,MultiGraph*> multi_cache;
extern "C" double gpu_batch(int kind,int count,const int*slots,const U* const*pages,const int*sizes,Timing*timing,double*done_us,const int*mandatory){
 if(count<1||count>8||(kind<0||kind>5))throw runtime_error("bad GPU batch kind/count");
 vector<Graph*>children;vector<cudaEvent_t>ends;vector<int>caps;string signature=to_string(kind);
 set<int>unique;
 for(int j=0;j<count;j++){if(!unique.insert(slots[j]).second)throw runtime_error("same query in two GPU jobs");gpu_use(slots[j]);int cap;
  if(kind==0||kind==2||kind==3||kind==4||kind==5){int n=sizes[j];int nd=kind==3?mandatory[j]:n;if(n<1||((kind==0||kind==4||kind==5)&&(c->wave_seen+n>c->wave_total||c->finalized))||(kind==2&&c->prefcount+n>MAXP))throw runtime_error("bad batched score");
   if(kind==3){if(!mandatory||nd<1||nd>n||c->wave_seen+nd>c->wave_total||c->finalized||c->prefcount+n-nd>64)throw runtime_error("bad mixed score");set_mixed<<<1,1,0,c->st>>>(c->mixed_nd,c->mixed_po,nd,c->prefcount);}
   CK(cudaMemcpyAsync(c->a.pages,pages[j],n*4,cudaMemcpyHostToDevice,c->st));set_wave_batch<<<1,1,0,c->st>>>(c->a,c->offset,n,kind==2?c->prefcount:c->wave_seen);
   cap=4;while(cap<n)cap*=2;gather<<<cap,256,0,c->st>>>(c->a,0,cap);if(kind==2){c->prefcount+=n;c->prefids.insert(c->prefids.end(),pages[j],pages[j]+n);}else if(kind==3){c->wave_seen+=nd;c->prefcount+=n-nd;c->prefids.insert(c->prefids.end(),pages[j]+nd,pages[j]+n);}else c->wave_seen+=n;
   c->last_fused=kind==5;children.push_back(kind==5?c->payload.at(cap)->fused:kind==4?c->payload.at(cap)->fresh:kind==2?c->payload.at(cap)->spec:(kind==3?c->payload.at(cap)->mixed:c->payload.at(cap)->batch));ends.push_back(c->payload.at(cap)->e[2]);
  }else{if(c->finalized||c->wave_seen!=c->wave_total||!c->wave_total)throw runtime_error("early batch merge");
   int n=128+3*(c->wave_seen+c->prefcount);cap=256;while(cap<n)cap*=2;set_merge_size<<<1,1,0,c->st>>>(c->actual,n);c->finalized=true;
   bool joined=c->prefcount>0;if(c->prefcount>64)throw runtime_error("speculative commit exceeds64-page budget");if(joined){CK(cudaMemcpyAsync(c->prefpages,c->prefids.data(),c->prefids.size()*4,cudaMemcpyHostToDevice,c->st));set_commit_spec<<<1,1,0,c->st>>>(c->prefn,c->prefoff,c->prefcount,128+3*c->wave_seen);}
   children.push_back(joined?c->merges.at(cap)->joined:c->merges.at(cap)->g);ends.push_back(c->merges.at(cap)->e[1]);signature+=joined?"j":"n";c->prefcount=0;c->prefids.clear();}
  caps.push_back(cap);signature+=':'+to_string(slots[j])+'-'+to_string(cap);
 }
 // Functional page materialization and parameter setup are outside GPU service,
 // as in v10. All independent measured kernels are launched in one DAG.
 for(int j=0;j<count;j++)CK(cudaStreamSynchronize(contexts[slots[j]]->st));
 if(!multi_cache.count(signature)){
  auto*m=new MultiGraph;CK(cudaEventCreate(&m->begin));CK(cudaEventCreate(&m->end));CK(cudaGraphCreate(&m->graph,0));
  cudaGraphNode_t begin,end;vector<cudaGraphNode_t>jobs(count);
  CK(cudaGraphAddEventRecordNode(&begin,m->graph,nullptr,0,m->begin));
  for(int j=0;j<count;j++)CK(cudaGraphAddChildGraphNode(&jobs[j],m->graph,&begin,1,children[j]->g));
  CK(cudaGraphAddEventRecordNode(&end,m->graph,jobs.data(),jobs.size(),m->end));
  CK(cudaGraphInstantiate(&m->exec,m->graph,0,0,0));m->done=ends;multi_cache[signature]=m;
 }
 auto*m=multi_cache.at(signature);CK(cudaGraphLaunch(m->exec,contexts[0]->st));CK(cudaEventSynchronize(m->end));
 double span=dtime(m->begin,m->end);
 for(int j=0;j<count;j++){gpu_use(slots[j]);done_us[j]=dtime(m->begin,m->done[j]);
  if(kind==0||kind==2||kind==3||kind==4||kind==5){auto*p=c->payload.at(caps[j]);timing[j]={dtime(p->e[0],p->e[1]),0,dtime(p->e[0],p->e[2])};}
  else{auto*p=c->merges.at(caps[j]);double v=dtime(p->e[0],p->e[1]);timing[j]={0,v,v};}
  if(done_us[j]>span+.01)throw runtime_error("GPU child ends beyond batch");
 }
 return span;
}

extern "C" double gpu_control_batch(int initial,int count,const int*slots,const int*queries,int extra,WaveInfo*out){
 if(count<1||count>8)throw runtime_error("bad control batch");vector<Graph*>children;string signature="control-"+to_string(initial)+"-"+to_string(extra);set<int>unique;
 for(int j=0;j<count;j++){if(!unique.insert(slots[j]).second)throw runtime_error("duplicate control slot");gpu_use(slots[j]);
  if(initial){c->qi=queries[j];c->k=extra;State s{};s.qi=c->qi;s.extra=extra;s.beam=128;s.width=64;s.epoch=++c->epoch;if(c->epoch>=(1<<20))throw runtime_error("prefetch epoch overflow");s.nonblocking=nonblocking_mode;c->prefcount=0;c->prefids.clear();*c->h=s;CK(cudaMemcpyAsync(c->initial_state,c->h,sizeof(State),cudaMemcpyHostToDevice,c->st));children.push_back(c->initial[extra]);}
  else{if(c->prefcount)throw runtime_error("uncommitted scores before navigation");if(!c->finalized||c->k!=extra)throw runtime_error("control before merge/wrong policy");children.push_back(c->meta[extra]);}
  signature+=':'+to_string(slots[j]);
 }
 if(initial)for(int j=0;j<count;j++)CK(cudaStreamSynchronize(contexts[slots[j]]->st));
 if(!multi_cache.count(signature)){
  auto*m=new MultiGraph;CK(cudaEventCreate(&m->begin));CK(cudaEventCreate(&m->end));CK(cudaGraphCreate(&m->graph,0));
  cudaGraphNode_t begin,pack,copy,end;vector<cudaGraphNode_t>jobs(count);
  CK(cudaGraphAddEventRecordNode(&begin,m->graph,nullptr,0,m->begin));
  for(int j=0;j<count;j++)CK(cudaGraphAddChildGraphNode(&jobs[j],m->graph,&begin,1,children[j]->g));
  int n=contexts.size();void*args[]={&state_table,&state_pack,&n};cudaKernelNodeParams params{};params.func=(void*)pack_states;params.gridDim=dim3(1);params.blockDim=dim3(32);params.kernelParams=args;
  CK(cudaGraphAddKernelNode(&pack,m->graph,jobs.data(),jobs.size(),&params));
  CK(cudaGraphAddMemcpyNode1D(&copy,m->graph,&pack,1,state_host,state_pack,n*sizeof(State),cudaMemcpyDeviceToHost));
  CK(cudaGraphAddEventRecordNode(&end,m->graph,&copy,1,m->end));CK(cudaGraphInstantiate(&m->exec,m->graph,0,0,0));multi_cache[signature]=m;
 }
 auto*m=multi_cache.at(signature);auto start=Clock::now();CK(cudaGraphLaunch(m->exec,contexts[0]->st));CK(cudaEventSynchronize(m->end));
 for(int j=0;j<count;j++){gpu_use(slots[j]);*c->h=state_host[slots[j]];auto&s=*c->h;if(s.error||s.round>=4096||s.npage>MAXP||s.ncache+s.npage>CACHEP)throw runtime_error("batched control state error");c->wave_total=s.npage;c->wave_seen=0;c->finalized=!s.npage;out[j]={s.npage,s.ndemand,s.done,s.error,s.round,s.ncache,0};}
 return elapsed(start);
}
extern "C" void gpu_mode(int mode){nonblocking_mode=mode>=2;}
extern "C" void gpu_demand_wave(int n){if(n<0||n>c->wave_total||c->wave_seen)throw runtime_error("bad demand wave configuration");c->wave_total=n;c->finalized=!n;}
extern "C" int gpu_pending_spec(){return c->prefcount;}
extern "C" void gpu_metrics(int*out){CK(cudaMemcpy(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost));out[0]=c->h->pref_expanded;out[1]=c->h->pref_referenced;}
extern "C" void gpu_answer(U*ids,int*hits,int*pages){K keys[10];CK(cudaMemcpy(keys,c->a.front,80,cudaMemcpyDeviceToHost));*hits=0;for(int i=0;i<10;i++){ids[i]=U(~keys[i]);for(int j=0;j<10;j++)*hits+=ids[i]==c->gt[c->qi*10+j];}CK(cudaMemcpy(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost));*pages=c->h->ncache;}
#ifdef NATIVE_MAIN
int main(int argc,char**argv){try{gpu_create();int kmax=argc>1?atoi(argv[1]):0;ofstream out(argc>2?argv[2]:"native.jsonl");out<<setprecision(12);for(int rep=-2;rep<3;rep++)for(int qi=(argc>3?atoi(argv[3]):80);qi<(argc>4?atoi(argv[4]):144);qi++){if(qi>=88&&qi<112)continue;for(int k=0;k<=kmax;k++){auto start=Clock::now();auto w=gpu_begin(qi,k);int rounds=0,demanded=0;double score=0,merge=0,control=w.control_us;vector<vector<U>>waves;while(!w.done){if(w.n){vector<U>p(w.n);if(rep==0)gpu_pages(p.data());Timing t=take_impl(nullptr,w.n,rep==0);Timing m=finish_impl(rep==0);score+=t.score_us;merge+=m.merge_us;rounds++;demanded+=w.nd;if(rep==0)waves.push_back(move(p));}w=gpu_next();control+=w.control_us;if(w.round>1000)throw runtime_error("round cap");}U ids[10];int hits,pages;gpu_answer(ids,&hits,&pages);double wall=elapsed(start);if(rep<0)continue;out<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"rep\":"<<rep<<",\"wall_us\":"<<wall<<",\"score_us\":"<<score<<",\"merge_us\":"<<merge<<",\"control_us\":"<<control<<",\"pages\":"<<pages<<",\"demand_pages\":"<<demanded<<",\"rounds\":"<<rounds<<",\"steps\":"<<w.round<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int i=0;i<10;i++)out<<(i?",":"")<<ids[i];out<<"],\"waves\":[";for(int j=0;j<waves.size();j++){out<<(j?",":"")<<"[";for(int i=0;i<waves[j].size();i++)out<<(i?",":"")<<waves[j][i];out<<"]";}out<<"]}\n";out.flush();} } }catch(exception&e){cerr<<e.what()<<endl;return 2;}}
#endif

extern "C" void gpu_fresh(int slot,FreshInfo*out){auto*x=contexts.at(slot);if(x->last_fused&&x->hostfi->sequence==x->seen_sequence){out->source=0xffffffff;for(auto&v:out->pages)v=0xffffffff;out->sequence=x->seen_sequence;return;}*out=*x->hostfi;if(x->last_fused)x->seen_sequence=out->sequence;}
