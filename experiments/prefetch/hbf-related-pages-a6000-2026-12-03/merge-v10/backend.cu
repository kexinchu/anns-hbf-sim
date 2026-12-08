#define main unused_original_main
#include "base_main.cu"
#undef main
#include "backend.h"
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
struct Scoring {
 Graph*g,*fast;cudaEvent_t e[3];
 Scoring(Dev a,int cap,cudaStream_t st,int*offset){for(auto&x:e)CK(cudaEventCreate(&x));
 auto launch=[=](bool measured){gather<<<cap,256,0,st>>>(a,0,cap);
 if(measured)CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));
 score_wave<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,a.keys,offset);
 if(measured)CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));
 advance<<<1,1,0,st>>>(a);
 if(measured)CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));};
 g=new Graph([&]{launch(true);},st);fast=new Graph([&]{launch(false);},st);}
};
struct Merge {
 Graph*g,*fast;cudaEvent_t e[2];
 Merge(Dev a,int cap,cudaStream_t st,int*actual,K*s1,K*s2,bool radix,bool final_faiss=false){for(auto&x:e)CK(cudaEventCreate(&x));
 auto launch=[=](bool measured){
 if(measured)CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));
 if(!radix||(final_faiss&&cap<=4096))wave_faiss<<<1,128,0,st>>>(a.keys,a.front,actual);
 else if(final_faiss){int blocks=(cap+1023)/1024;radix_tile_top128<<<blocks,128,0,st>>>(a.keys,s1,cap,actual);fixed_faiss<<<1,128,0,st>>>(s1,a.front,blocks*128);}
 else{const K*in=a.keys;int n=cap;bool first=true;int turn=0;
  while(true){int blocks=(n+1023)/1024;K*out=blocks==1?a.front:(turn%2?s2:s1);
   radix_tile_top128<<<blocks,128,0,st>>>(in,out,n,first?actual:nullptr);
   if(blocks==1)break;in=out;n=blocks*128;first=false;turn++;}}
 if(measured)CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));};
 g=new Graph([&]{launch(true);},st);fast=new Graph([&]{launch(false);},st);}
};
struct Context{Dev a;U*pref;int*offset,*actual;K*s1,*s2;cudaStream_t st;State*h;Graph*meta[5];map<int,Scoring*>payload;map<int,Merge*>merges;vector<U>gt;int epoch=0,qi=0,k=0,wave_total=0,wave_seen=0;bool finalized=true,radix=true;};
static Context*c;
extern "C" void gpu_create(){CK(cudaSetDevice(0));c=new Context;c->a=setup();CK(cudaFree(c->a.centers));c->a.centers=nullptr;c->pref=alloc<U>(NP);CK(cudaMemset(c->pref,0,NP*4));CK(cudaStreamCreate(&c->st));CK(cudaMallocHost(&c->h,sizeof(State)));c->gt=load<U>("gt.u32",1760);
 c->offset=alloc<int>(1);c->actual=alloc<int>(1);c->s1=alloc<K>(16384);c->s2=alloc<K>(16384);c->radix=!(getenv("MERGE_IMPL")&&string(getenv("MERGE_IMPL"))=="faiss");
 for(int k=0;k<=4;k++)c->meta[k]=new Graph([=]{prepare<<<1,256,0,c->st>>>(c->a);demand<<<32,128,0,c->st>>>(c->a);set_demand<<<1,1,0,c->st>>>(c->a);if(k){related_per_anchor<<<32,128,0,c->st>>>(c->a,c->pref);mark_extras<<<256,128,0,c->st>>>(c->a);}},c->st);
 for(int cap=4;cap<=MAXP;cap*=2)c->payload[cap]=new Scoring(c->a,cap,c->st,c->offset);
 map<int,int>policy;ifstream config("merge_policy.cfg");int pc,pm;while(config>>pc>>pm)policy[pc]=pm;
 for(int cap=256;cap<=131072;cap*=2){int mode=policy.count(cap)?policy[cap]:2;
 if(getenv("MERGE_IMPL")){string m=getenv("MERGE_IMPL");mode=m=="faiss"?0:(m=="radix"?1:2);}
 c->merges[cap]=new Merge(c->a,cap,c->st,c->actual,c->s1,c->s2,mode!=0,mode==2);}
 CK(cudaStreamSynchronize(c->st));}
WaveInfo state(double us){CK(cudaMemcpyAsync(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost,c->st));CK(cudaStreamSynchronize(c->st));auto&s=*c->h;if(s.error||s.npage>MAXP||s.ncache+s.npage>CACHEP)throw runtime_error("GPU capacity/state error");c->wave_total=s.npage;c->wave_seen=0;c->finalized=!s.npage;return {s.npage,s.ndemand,s.done,s.error,s.round,s.ncache,us};}
extern "C" WaveInfo gpu_begin(int qi,int k){c->qi=qi;c->k=k;State s{};s.qi=qi;s.extra=k;s.beam=128;s.width=64;s.epoch=++c->epoch;auto t=Clock::now();init_query<<<1,256,0,c->st>>>(c->a,s);if(k){related_per_anchor<<<1,128,0,c->st>>>(c->a,c->pref);mark_extras<<<256,128,0,c->st>>>(c->a);}auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" WaveInfo gpu_next(){if(!c->finalized)throw runtime_error("navigation before exact wave merge");auto t=Clock::now();c->meta[c->k]->launch(c->st);auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" void gpu_pages(U*out){CK(cudaMemcpy(out,c->a.pages,c->h->npage*4,cudaMemcpyDeviceToHost));}
Timing take_impl(const U*pages,int n,bool measured){if(n<1||n>MAXP||c->wave_seen+n>c->wave_total||c->finalized)throw runtime_error("bad GPU batch");if(pages)CK(cudaMemcpyAsync(c->a.pages,pages,n*4,cudaMemcpyHostToDevice,c->st));set_wave_batch<<<1,1,0,c->st>>>(c->a,c->offset,n,c->wave_seen);int cap=4;while(cap<n)cap*=2;auto*p=c->payload.at(cap);c->wave_seen+=n;
 if(!measured){p->fast->launch(c->st);return {};}
 p->g->launch(c->st);CK(cudaEventSynchronize(p->e[2]));return {dtime(p->e[0],p->e[1]),0,dtime(p->e[0],p->e[2])};}
extern "C" Timing gpu_take(const U*pages,int n){return take_impl(pages,n,true);}
Timing finish_impl(bool measured){if(c->finalized||!c->wave_total||c->wave_seen!=c->wave_total)throw runtime_error("incomplete/double wave merge");int n=128+3*c->wave_seen,cap=256;while(cap<n)cap*=2;set_merge_size<<<1,1,0,c->st>>>(c->actual,n);auto*p=c->merges.at(cap);c->finalized=true;
 if(!measured){p->fast->launch(c->st);return {};}
 p->g->launch(c->st);CK(cudaEventSynchronize(p->e[1]));double us=dtime(p->e[0],p->e[1]);return {0,us,us};}
extern "C" Timing gpu_finalize(){return finish_impl(true);}
extern "C" void gpu_answer(U*ids,int*hits,int*pages){K keys[10];CK(cudaMemcpy(keys,c->a.front,80,cudaMemcpyDeviceToHost));*hits=0;for(int i=0;i<10;i++){ids[i]=U(~keys[i]);for(int j=0;j<10;j++)*hits+=ids[i]==c->gt[c->qi*10+j];}CK(cudaMemcpy(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost));*pages=c->h->ncache;}
#ifdef NATIVE_MAIN
int main(int argc,char**argv){try{gpu_create();int kmax=argc>1?atoi(argv[1]):0;ofstream out(argc>2?argv[2]:"native.jsonl");out<<setprecision(12);for(int rep=-2;rep<3;rep++)for(int qi=(argc>3?atoi(argv[3]):80);qi<(argc>4?atoi(argv[4]):144);qi++){if(qi>=88&&qi<112)continue;for(int k=0;k<=kmax;k++){auto start=Clock::now();auto w=gpu_begin(qi,k);int rounds=0,demanded=0;double score=0,merge=0,control=w.control_us;vector<vector<U>>waves;while(!w.done){if(w.n){vector<U>p(w.n);if(rep==0)gpu_pages(p.data());Timing t=take_impl(nullptr,w.n,rep==0);Timing m=finish_impl(rep==0);score+=t.score_us;merge+=m.merge_us;rounds++;demanded+=w.nd;if(rep==0)waves.push_back(move(p));}w=gpu_next();control+=w.control_us;if(w.round>1000)throw runtime_error("round cap");}U ids[10];int hits,pages;gpu_answer(ids,&hits,&pages);double wall=elapsed(start);if(rep<0)continue;out<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"rep\":"<<rep<<",\"wall_us\":"<<wall<<",\"score_us\":"<<score<<",\"merge_us\":"<<merge<<",\"control_us\":"<<control<<",\"pages\":"<<pages<<",\"demand_pages\":"<<demanded<<",\"rounds\":"<<rounds<<",\"steps\":"<<w.round<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int i=0;i<10;i++)out<<(i?",":"")<<ids[i];out<<"],\"waves\":[";for(int j=0;j<waves.size();j++){out<<(j?",":"")<<"[";for(int i=0;i<waves[j].size();i++)out<<(i?",":"")<<waves[j][i];out<<"]";}out<<"]}\n";out.flush();} } }catch(exception&e){cerr<<e.what()<<endl;return 2;}}
#endif
