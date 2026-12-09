#define main inherited_v4_main
#include "base_main.cu"
#undef main
#include <random>
// v4 payload, exact FP32 scoring and bounded selection are unchanged.
// A separate bounded page frontier supplies at most one demand + 16 extras.
constexpr int PQCAP=512, CAND=PQCAP+17*192;
struct Pages {K *queue,*cand; U*discovered; int*count;};
__device__ float center_score(Dev a,U p){float s=0;for(int d=0;d<D;d++)s+=a.centers[(size_t)p*D+d]*a.queries[(size_t)a.s->qi*D+d];return s;}
__global__ void page_init(Dev a,Pages p,State s){
 int i=threadIdx.x; if(i==0){*a.s=s;a.s->ncache=0;a.s->npage=0;*p.count=4;}
 for(int j=i;j<512;j+=256){a.front[j]=0;p.queue[j]=0;}
 __syncthreads();if(i<4){U id=a.inv[i*(N/4)]/3;p.discovered[id]=s.epoch;p.queue[i]=key(center_score(a,id),id);}
}
__global__ void choose(Dev a,Pages p,int extra,int rule,int remaining){
 // 0 = ordinary widening; 1 = graph-count; 2 = graph-shortlist centroid;
 // 3 = deterministic hashed shortlist control. All are causal metadata reads.
 __shared__ U dp; __shared__ K ranks[32];
 if(threadIdx.x==0){dp=0xffffffff;for(int j=0;j<PQCAP;j++)if(p.queue[j]&&a.seen[ident(p.queue[j])]!=(U)a.s->epoch){dp=ident(p.queue[j]);break;}}
 __syncthreads();U demandpage=dp;
 int jj=threadIdx.x;if(jj<32){K rk=0;if(dp!=0xffffffff){U v=a.dir[(size_t)dp*32+jj];if(v!=0xffffffff){rk=rule==1?(K(a.counts[(size_t)dp*32+jj])<<32)|U(~v):rule==2?key(center_score(a,v),v):(K((v*2654435761u)^12345u)<<32)|U(~v);}}ranks[jj]=rk;}
 __syncthreads();if(threadIdx.x)return;int n=0;
 for(int j=0;j<PQCAP;j++)if(p.queue[j]&&a.seen[ident(p.queue[j])]!=(U)a.s->epoch){demandpage=ident(p.queue[j]);break;}
 a.s->npage=0;a.s->done=demandpage==0xffffffff;if(a.s->done)return;
 a.pages[n++]=demandpage;a.seen[demandpage]=a.s->epoch;
 for(int k=0;k<extra&&n<remaining;k++){
  K best=0;U selected=0xffffffff;
  if(rule==0){for(int j=0;j<PQCAP;j++)if(p.queue[j]){U v=ident(p.queue[j]);if(a.seen[v]!=(U)a.s->epoch){selected=v;break;}}}
  else for(int j=0;j<32;j++){U v=a.dir[(size_t)demandpage*32+j];if(v==0xffffffff||a.seen[v]==(U)a.s->epoch)continue;
   K rank=ranks[j];
   if(rank>best){best=rank;selected=v;}}
  if(selected==0xffffffff)break;a.pages[n++]=selected;a.seen[selected]=a.s->epoch;
 }
 a.s->npage=n;a.s->ndemand=1;
}
__global__ void discover(Dev a,Pages p){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<PQCAP){K k=p.queue[i];p.cand[i]=k&&a.seen[ident(k)]!=(U)a.s->epoch?k:0;}
 if(i<17*192){K k=0;int pg=i/192,r=(i%192)/64,j=i%64;
  if(pg<a.s->npage){U page=a.pages[pg];if(page*3+r<N){
   // Only arrived cache bytes expose graph edges, never backing graph reads.
   U id=((U*)(a.cache+(size_t)a.slot[page]*4096+r*1056+800))[j];U dest=a.inv[id]/3;
   if(a.seen[dest]!=(U)a.s->epoch&&atomicExch(p.discovered+dest,U(a.s->epoch))!=(U)a.s->epoch)k=key(center_score(a,dest),dest);
  }}p.cand[PQCAP+i]=k;
 }
}
__global__ void merge_pages(Pages p){select_top(p.cand,CAND,p.queue,PQCAP);}
struct CapPayload {
 Graph*g;cudaEvent_t gs[2],ge[2],ds[2],de[2],cs[2],ce[2],ready[2],done[2],fork;int parts,sz[2];
 CapPayload(Dev a,int n,bool overlap,bool prof,cudaStream_t st,cudaStream_t rs){parts=overlap&&n>1?2:1;sz[0]=parts==2?1:n;sz[1]=n-1;
 for(int j=0;j<2;j++){for(auto e:{&gs[j],&ge[j],&ds[j],&de[j],&cs[j],&ce[j]})CK(cudaEventCreate(e));CK(cudaEventCreateWithFlags(&ready[j],cudaEventDisableTiming));CK(cudaEventCreateWithFlags(&done[j],cudaEventDisableTiming));}CK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
 g=new Graph([&]{int off=0;if(parts==2){CK(cudaEventRecord(fork,st));CK(cudaStreamWaitEvent(rs,fork));}
  for(int j=0;j<parts;j++){auto r=parts==2?rs:st;
   if(prof)CK(cudaEventRecordWithFlags(gs[j],r,cudaEventRecordExternal));gather<<<sz[j],256,0,r>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(ge[j],r,cudaEventRecordExternal));
   if(parts==2){CK(cudaEventRecord(ready[j],r));CK(cudaStreamWaitEvent(st,ready[j]));}
   if(prof){CK(cudaEventRecordWithFlags(cs[j],st,cudaEventRecordExternal));CK(cudaEventRecordWithFlags(ds[j],st,cudaEventRecordExternal));}
   score_pages<<<max(4,(sz[j]*3*32+127)/128),128,0,st>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(de[j],st,cudaEventRecordExternal));
   merge_front<<<1,128,0,st>>>(a,off,sz[j]);if(prof)CK(cudaEventRecordWithFlags(ce[j],st,cudaEventRecordExternal));off+=sz[j];
  }advance<<<1,1,0,st>>>(a);
 },st);
 }
};
int main(int argc,char**argv){try{
 CK(cudaSetDevice(0));Dev a=setup();Pages p{alloc<K>(512),alloc<K>(CAND),alloc<U>(NP),alloc<int>(1)};CK(cudaMemset(p.discovered,0,NP*4));
 cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*h;CK(cudaMallocHost(&h,sizeof(State)));K*ans;CK(cudaMallocHost(&ans,512*8));auto gt=load<U>("gt.u32",1760);
 map<tuple<int,int,int>,CapPayload*>pay;for(int n=1;n<=17;n++)for(int ov=0;ov<2;ov++)for(int pro=0;pro<2;pro++)pay[{n,ov,pro}]=new CapPayload(a,n,ov,pro,st,rs);
 Graph update([&]{discover<<<32,128,0,st>>>(a,p);merge_pages<<<1,128,0,st>>>(p);},st);
 int epoch=0;ofstream out("runs.jsonl"),tr("traces.jsonl");out<<setprecision(10);tr<<setprecision(10);
 int q0=argc>1?atoi(argv[1]):80,q1=argc>2?atoi(argv[2]):84,maxbudget=argc>3?atoi(argv[3]):8192;
 vector<pair<int,int>> configs={{0,0}};for(int ex:{2,4,8,16})for(int rule:{0,1,2,3})configs.push_back({ex,rule});
 if(argc>4&&atoi(argv[4])==1)configs={{0,0},{8,1},{8,2},{8,0},{16,1},{16,2},{16,0}};
 map<tuple<int,int,int>,int> selected; if(argc>4&&string(argv[4])=="--selected"){ifstream f("validation.cfg");int ex,rule,ov,b;while(f>>ex>>rule>>ov>>b)selected[{ex,rule,ov}]=b;if(selected.empty())throw runtime_error("empty validation config");}
 mt19937 rng(20261203);
 for(int qi=q0;qi<q1;qi++){shuffle(configs.begin(),configs.end(),rng);for(auto [ex,rule]:configs)for(int ov=0;ov<2;ov++){if(!ex&&ov)continue;if(!selected.empty()&&!selected.count({ex,rule,ov}))continue;int cfgbudget=selected.empty()?maxbudget:selected.at({ex,rule,ov});
 for(int rep=-1;rep<4;rep++){bool pro=rep==3;int limit=rep==-1?64:cfgbudget;State init{};init.beam=128;init.qi=qi;init.epoch=++epoch;
 auto start=Clock::now();page_init<<<1,256,0,st>>>(a,p,init);int total=0,round=0,checkpoint=64;double dist=0,comp=0,gath=0;
 while(total<limit){choose<<<1,128,0,st>>>(a,p,ex,rule,min(limit-total,checkpoint-total));CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));if(h->done)break;int n=h->npage;if(n<1||n>17||total+n>CACHEP)throw runtime_error("page budget");
 auto*pp=pay.at({n,ov,int(pro)});pp->g->launch(st);update.launch(st);CK(cudaStreamSynchronize(st));total+=n;round++;
 if(pro){vector<U>pages(n);CK(cudaMemcpy(pages.data(),a.pages,n*4,cudaMemcpyDeviceToHost));tr<<"{\"query\":"<<qi<<",\"extra\":"<<ex<<",\"rule\":"<<rule<<",\"overlap\":"<<ov<<",\"round\":"<<round<<",\"pages\":[";for(int j=0;j<n;j++)tr<<(j?",":"")<<pages[j];tr<<"],\"parts\":[";
 for(int j=0;j<pp->parts;j++){double d=dtime(pp->ds[j],pp->de[j]),c=dtime(pp->cs[j],pp->ce[j]),g=dtime(pp->gs[j],pp->ge[j]);dist+=d;comp+=c;gath+=g;tr<<(j?",":"")<<"{\"n\":"<<pp->sz[j]<<",\"distance_us\":"<<d<<",\"compute_us\":"<<c<<",\"gather_us\":"<<g<<"}";}tr<<"]}\n";
 }
 if(total==checkpoint||total==limit){double wall=elapsed(start);CK(cudaMemcpy(ans,a.front,128*8,cudaMemcpyDeviceToHost));int hits=0;for(int i=0;i<10;i++)for(int j=0;j<10;j++)hits+=(U(~ans[i])==gt[qi*10+j]); // replaced below
 out<<"{\"query\":"<<qi<<",\"extra\":"<<ex<<",\"rule\":"<<rule<<",\"overlap\":"<<ov<<",\"rep\":"<<rep<<",\"budget\":"<<total<<",\"rounds\":"<<round<<",\"wall_us\":"<<wall<<",\"distance_us\":"<<dist<<",\"compute_us\":"<<comp<<",\"gather_us\":"<<gath<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int j=0;j<10;j++)out<<(j?",":"")<<U(~ans[j]);out<<"]}\n";checkpoint*=2;
 }
 }out.flush();tr.flush();
 }cout<<"DONE "<<qi<<" "<<ex<<" "<<rule<<" "<<ov<<endl;}}
 }catch(exception&e){cerr<<e.what()<<endl;return 2;}return 0;}
