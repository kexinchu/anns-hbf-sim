#define main inherited_v4_main
#include "base_main.cu"
#undef main
#include <random>
#include "payload.cuh"
struct Control {U pending[4096],chosen[64],parent;int pos,count,expanded,batches;};
__global__ void start_search(Dev a,Control*c,State s){
 if(threadIdx.x==0){*a.s=s;c->parent=0xffffffff;c->pos=0;c->count=4;c->expanded=0;c->batches=0;for(int j=0;j<4;j++)c->pending[j]=a.inv[j*(N/4)]/3;}
 for(int i=threadIdx.x;i<512;i+=256)a.front[i]=0;
}
// A demand page is exposed by a genuinely expanded node whose record is cached.
// Preserve v4's width64 node expansion; process that batch's known demands in
// small groups before choosing the next batch. Prefetched scores affect it.
__global__ void next_group(Dev a,Control*c,int extra){
 if(threadIdx.x)return;a.s->npage=0;a.s->done=0;
 U demandpage=0xffffffff;
 while(demandpage==0xffffffff){
  while(c->pos<c->count){int at=c->pos++;U p=c->pending[at];if(a.seen[p]!=(U)a.s->epoch){demandpage=p;c->parent=c->batches?c->chosen[at/64]:0xffffffff;break;}}
  if(demandpage!=0xffffffff)break;
  int selected=0;
  for(int j=0;j<a.s->beam&&selected<a.s->width;j++)if(a.front[j]){U v=ident(a.front[j]);if(a.expanded[v]!=(U)a.s->epoch){c->chosen[selected++]=v;a.expanded[v]=a.s->epoch;}}
  if(!selected){a.s->done=1;return;}
  c->expanded+=selected;c->batches++;c->pos=0;c->count=selected*64;
  for(int i=0;i<selected;i++){
   U node=c->chosen[i],p=a.inv[node]/3,r=a.inv[node]%3;
   if(a.seen[p]!=(U)a.s->epoch||a.slot[p]>=(U)a.s->ncache){a.s->error=5;a.s->done=1;return;}
   const U*edges=(const U*)(a.cache+(size_t)a.slot[p]*4096+r*1056+800);
   for(int j=0;j<64;j++)c->pending[i*64+j]=a.inv[edges[j]]/3;
  }
 }
 int n=1;a.pages[0]=demandpage;a.seen[demandpage]=a.s->epoch;
 // A+1 ... A+k are the first k unvisited graph-related pages, not physical IDs.
 // The static directory is edge-count descending, with ID ties, built from graph.
 for(int j=0;j<32&&n<extra+1;j++){
  U p=a.dir[(size_t)demandpage*32+j];
  if(p!=0xffffffff&&a.seen[p]!=(U)a.s->epoch){a.pages[n++]=p;a.seen[p]=a.s->epoch;}
 }
 a.s->npage=n;a.s->ndemand=1;
}
int main(int argc,char**argv){try{
 CK(cudaSetDevice(0));Dev a=setup();cudaFree(a.centers);a.centers=nullptr;
 Control*c=alloc<Control>(1);Control*hc;CK(cudaMallocHost(&hc,sizeof(Control)));
 cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*h;CK(cudaMallocHost(&h,sizeof(State)));K*ans;CK(cudaMallocHost(&ans,512*8));auto gt=load<U>("gt.u32",1760);
 int latency_ns=argc>4?atoi(argv[4])*1000:0;
 map<tuple<int,int,int>,CapPayload*>pay;for(int n=1;n<=5;n++)for(int ov=0;ov<2;ov++)for(int pro=0;pro<2;pro++)pay[{n,ov,pro}]=new CapPayload(a,n,ov,pro,st,rs,latency_ns);
 int q0=argc>1?atoi(argv[1]):80,q1=argc>2?atoi(argv[2]):82,mode=argc>3?atoi(argv[3]):0;
 vector<tuple<int,int,int>>configs;
 if(mode==2){ifstream f("selected.cfg");int b,k,o;while(f>>b>>k>>o)configs.emplace_back(b,k,o);if(configs.empty())throw runtime_error("empty selected.cfg");}
 else for(int b:mode==1?vector<int>{128}:vector<int>{32,64,128})for(int k=0;k<=4;k++)for(int ov=0;ov<=1;ov++)if(k||!ov)configs.emplace_back(b,k,ov);
 ofstream out("runs.jsonl"),tr("traces.jsonl");out<<setprecision(10);tr<<setprecision(10);int epoch=0;mt19937 rng(61203);
 for(int qi=q0;qi<q1;qi++){shuffle(configs.begin(),configs.end(),rng);for(auto[beam,k,ov]:configs){
 for(int rep=-1;rep<4;rep++){
  bool pro=rep==3;State init{};init.beam=beam;init.width=64;init.qi=qi;init.epoch=++epoch;int rounds=0;double ds=0,cs=0,gs=0;bool truncated=false;
  auto begin=Clock::now();start_search<<<1,256,0,st>>>(a,c,init);
  while(true){next_group<<<1,1,0,st>>>(a,c,k);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));if(h->error)throw runtime_error("cached adjacency violation");if(h->done)break;
   if(h->npage<1||h->npage>k+1||h->ncache+h->npage>CACHEP)throw runtime_error("capacity/page cap");
   if(rep==-1&&rounds>=16){truncated=true;break;}
   auto*p=pay.at({h->npage,ov,int(pro)});p->g->launch(st);rounds++;
   if(pro){CK(cudaStreamSynchronize(st));vector<U>pages(h->npage);CK(cudaMemcpy(pages.data(),a.pages,pages.size()*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(hc,c,sizeof(Control),cudaMemcpyDeviceToHost));
    tr<<"{\"query\":"<<qi<<",\"beam\":"<<beam<<",\"extra\":"<<k<<",\"overlap\":"<<ov<<",\"round\":"<<rounds<<",\"parent\":"<<hc->parent<<",\"expanded\":"<<hc->expanded<<",\"pages\":[";
    for(int j=0;j<pages.size();j++)tr<<(j?",":"")<<pages[j];tr<<"],\"latency_ns\":"<<latency_ns;
    if(latency_ns){vector<unsigned long long>arr(pages.size());CK(cudaMemcpy(arr.data(),p->arrivals,arr.size()*8,cudaMemcpyDeviceToHost));tr<<",\"arrival_ns\":[";for(int j=0;j<arr.size();j++)tr<<(j?",":"")<<arr[j];tr<<"]";}tr<<",\"parts\":[";
    for(int j=0;j<p->parts;j++){double d=dtime(p->ds[j],p->de[j]),cc=dtime(p->cs[j],p->ce[j]),g=dtime(p->gs[j],p->ge[j]);ds+=d;cs+=cc;gs+=g;tr<<(j?",":"")<<"{\"n\":"<<p->sz[j]<<",\"distance_us\":"<<d<<",\"compute_us\":"<<cc<<",\"gather_us\":"<<g<<"}";}tr<<"]}\n";
   }
  }
  CK(cudaMemcpyAsync(ans,a.front,beam*8,cudaMemcpyDeviceToHost,st));CK(cudaMemcpyAsync(hc,c,sizeof(Control),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));double us=elapsed(begin);
  if(rep<0)continue;int hits=0;for(int i=0;i<10;i++)for(int j=0;j<10;j++)hits+=(U(~ans[i])==gt[qi*10+j]);
  out<<"{\"query\":"<<qi<<",\"beam\":"<<beam<<",\"extra\":"<<k<<",\"overlap\":"<<ov<<",\"rep\":"<<rep<<",\"wall_us\":"<<us<<",\"recall\":"<<hits/10.<<",\"pages\":"<<h->ncache<<",\"rounds\":"<<rounds<<",\"expanded\":"<<hc->expanded<<",\"distance_us\":"<<ds<<",\"compute_us\":"<<cs<<",\"gather_us\":"<<gs<<",\"ids\":[";
  for(int j=0;j<10;j++)out<<(j?",":"")<<U(~ans[j]);out<<"],\"latency_ns\":"<<latency_ns<<",\"width\":64,\"search_rounds\":"<<hc->batches<<"}\n";out.flush();tr.flush();
 }cout<<"DONE "<<qi<<" "<<beam<<" "<<k<<" "<<ov<<endl;}}
 }catch(exception&e){cerr<<e.what()<<endl;return 2;}return 0;}
