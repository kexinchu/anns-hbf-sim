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
struct Scoring {
 Graph*g,*fast;cudaEvent_t e[3];
 Scoring(Dev a,int cap,cudaStream_t st){for(auto&x:e)CK(cudaEventCreate(&x));
 g=new Graph([&]{gather<<<cap,256,0,st>>>(a,0,cap);
 CK(cudaEventRecordWithFlags(e[0],st,cudaEventRecordExternal));
 score_pages<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,0,cap);
 CK(cudaEventRecordWithFlags(e[1],st,cudaEventRecordExternal));
 merge_front<<<1,128,0,st>>>(a,0,cap);
 advance<<<1,1,0,st>>>(a);
 CK(cudaEventRecordWithFlags(e[2],st,cudaEventRecordExternal));},st);fast=new Graph([=]{gather<<<cap,256,0,st>>>(a,0,cap);score_pages<<<max(4,(cap*3*32+127)/128),128,0,st>>>(a,0,cap);merge_front<<<1,128,0,st>>>(a,0,cap);advance<<<1,1,0,st>>>(a);},st);}
};
struct Context{Dev a;U*pref;cudaStream_t st;State*h;Graph*meta[5];map<int,Scoring*>payload;vector<U>gt;int epoch=0,qi=0,k=0;};
static Context*c;
extern "C" void gpu_create(){CK(cudaSetDevice(0));c=new Context;c->a=setup();CK(cudaFree(c->a.centers));c->a.centers=nullptr;c->pref=alloc<U>(NP);CK(cudaMemset(c->pref,0,NP*4));CK(cudaStreamCreate(&c->st));CK(cudaMallocHost(&c->h,sizeof(State)));c->gt=load<U>("gt.u32",1760);
 for(int k=0;k<=4;k++)c->meta[k]=new Graph([=]{prepare<<<1,256,0,c->st>>>(c->a);demand<<<32,128,0,c->st>>>(c->a);set_demand<<<1,1,0,c->st>>>(c->a);if(k){related_per_anchor<<<32,128,0,c->st>>>(c->a,c->pref);mark_extras<<<256,128,0,c->st>>>(c->a);}},c->st);
 for(int cap=4;cap<=MAXP;cap*=2)c->payload[cap]=new Scoring(c->a,cap,c->st);
 CK(cudaStreamSynchronize(c->st));}
WaveInfo state(double us){CK(cudaMemcpyAsync(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost,c->st));CK(cudaStreamSynchronize(c->st));auto&s=*c->h;if(s.error||s.npage>MAXP||s.ncache+s.npage>CACHEP)throw runtime_error("GPU capacity/state error");return {s.npage,s.ndemand,s.done,s.error,s.round,s.ncache,us};}
extern "C" WaveInfo gpu_begin(int qi,int k){c->qi=qi;c->k=k;State s{};s.qi=qi;s.extra=k;s.beam=128;s.width=64;s.epoch=++c->epoch;auto t=Clock::now();init_query<<<1,256,0,c->st>>>(c->a,s);if(k){related_per_anchor<<<1,128,0,c->st>>>(c->a,c->pref);mark_extras<<<256,128,0,c->st>>>(c->a);}auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" WaveInfo gpu_next(){auto t=Clock::now();c->meta[c->k]->launch(c->st);auto w=state(0);w.control_us=elapsed(t);return w;}
extern "C" void gpu_pages(U*out){CK(cudaMemcpy(out,c->a.pages,c->h->npage*4,cudaMemcpyDeviceToHost));}
extern "C" Timing gpu_take(const U*pages,int n){if(n<1||n>MAXP)throw runtime_error("bad GPU batch");if(pages)CK(cudaMemcpyAsync(c->a.pages,pages,n*4,cudaMemcpyHostToDevice,c->st));set_batch<<<1,1,0,c->st>>>(c->a,n);int cap=4;while(cap<n)cap*=2;auto*p=c->payload.at(cap);p->g->launch(c->st);CK(cudaEventSynchronize(p->e[2]));return {dtime(p->e[0],p->e[1]),dtime(p->e[1],p->e[2]),dtime(p->e[0],p->e[2])};}
extern "C" void gpu_answer(U*ids,int*hits,int*pages){K keys[10];CK(cudaMemcpy(keys,c->a.front,80,cudaMemcpyDeviceToHost));*hits=0;for(int i=0;i<10;i++){ids[i]=U(~keys[i]);for(int j=0;j<10;j++)*hits+=ids[i]==c->gt[c->qi*10+j];}CK(cudaMemcpy(c->h,c->a.s,sizeof(State),cudaMemcpyDeviceToHost));*pages=c->h->ncache;}
#ifdef NATIVE_MAIN
int main(int argc,char**argv){try{gpu_create();int kmax=argc>1?atoi(argv[1]):0;ofstream out(argc>2?argv[2]:"native.jsonl");out<<setprecision(12);for(int rep=-2;rep<3;rep++)for(int qi=80;qi<144;qi++){if(qi>=88&&qi<112)continue;for(int k=0;k<=kmax;k++){auto start=Clock::now();auto w=gpu_begin(qi,k);int rounds=0,demanded=0;double score=0,merge=0,control=w.control_us;vector<vector<U>>waves;while(!w.done){if(w.n){vector<U>p(w.n);if(rep==0)gpu_pages(p.data());Timing t{};if(rep==0)t=gpu_take(nullptr,w.n);else{int cap=4;while(cap<w.n)cap*=2;c->payload.at(cap)->fast->launch(c->st);}score+=t.score_us;merge+=t.merge_us;rounds++;demanded+=w.nd;if(rep==0)waves.push_back(move(p));}w=gpu_next();control+=w.control_us;if(w.round>1000)throw runtime_error("round cap");}U ids[10];int hits,pages;gpu_answer(ids,&hits,&pages);double wall=elapsed(start);if(rep<0)continue;out<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"rep\":"<<rep<<",\"wall_us\":"<<wall<<",\"score_us\":"<<score<<",\"merge_us\":"<<merge<<",\"control_us\":"<<control<<",\"pages\":"<<pages<<",\"demand_pages\":"<<demanded<<",\"rounds\":"<<rounds<<",\"steps\":"<<w.round<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int i=0;i<10;i++)out<<(i?",":"")<<ids[i];out<<"],\"waves\":[";for(int j=0;j<waves.size();j++){out<<(j?",":"")<<"[";for(int i=0;i<waves[j].size();i++)out<<(i?",":"")<<waves[j][i];out<<"]";}out<<"]}\n";out.flush();} } }catch(exception&e){cerr<<e.what()<<endl;return 2;}}
#endif
