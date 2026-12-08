#include "kernels.cuh"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <functional>
#include <map>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cmath>
using namespace std;using Clock=chrono::steady_clock;
#define CK(x) do{auto ck_result=(x);if(ck_result!=cudaSuccess){cerr<<__LINE__<<":"<<cudaGetErrorString(ck_result)<<endl;exit(2);}}while(0)
double elapsed(Clock::time_point t){return chrono::duration<double,micro>(Clock::now()-t).count();}
template<class T>T*alloc(size_t n){T*p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>T*loadgpu(string path,size_t n){int fd=open(path.c_str(),O_RDONLY);if(fd<0)throw runtime_error(path);void*m=mmap(0,n*sizeof(T),PROT_READ,MAP_PRIVATE,fd,0);if(m==MAP_FAILED)throw runtime_error("mmap");T*d=alloc<T>(n);CK(cudaMemcpy(d,m,n*sizeof(T),cudaMemcpyHostToDevice));munmap(m,n*sizeof(T));close(fd);return d;}
template<class T>vector<T>load(string p,size_t n){vector<T>v(n);ifstream f(p,ios::binary);if(!f.read((char*)v.data(),n*sizeof(T)))throw runtime_error(p);return v;}
float dtime(cudaEvent_t a,cudaEvent_t b){float v;CK(cudaEventElapsedTime(&v,a,b));return v*1000;}
K hkey(float s,U id){U b;memcpy(&b,&s,4);b=(b&0x80000000u)?~b:(b^0x80000000u);return (K(b)<<32)|U(~id);}
struct Graph{cudaGraph_t g;cudaGraphExec_t e;Graph(function<void()>f,cudaStream_t st){CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));f();CK(cudaStreamEndCapture(st,&g));CK(cudaGraphInstantiate(&e,g,0,0,0));}void launch(cudaStream_t st){CK(cudaGraphLaunch(e,st));}~Graph(){cudaGraphExecDestroy(e);cudaGraphDestroy(g);}};
pair<double,double>bench(function<void()>f,cudaStream_t st){
 for(int i=0;i<5;i++)f();CK(cudaStreamSynchronize(st));Graph graph(f,st);cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));vector<double>native,captured;
 for(int rep=0;rep<9;rep++){CK(cudaEventRecord(a,st));for(int i=0;i<100;i++)f();CK(cudaEventRecord(b,st));CK(cudaEventSynchronize(b));native.push_back(dtime(a,b)/100);
 CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));for(int i=0;i<100;i++)f();cudaGraph_t gg;cudaGraphExec_t ee;CK(cudaStreamEndCapture(st,&gg));CK(cudaGraphInstantiate(&ee,gg,0,0,0));CK(cudaEventRecord(a,st));CK(cudaGraphLaunch(ee,st));CK(cudaEventRecord(b,st));CK(cudaEventSynchronize(b));captured.push_back(dtime(a,b)/100);cudaGraphExecDestroy(ee);cudaGraphDestroy(gg);}
 static ofstream raw("micro_samples.jsonl");static int sample_id=0;raw<<"{\"case\":"<<sample_id++<<",\"native_us\":[";for(int i=0;i<9;i++)raw<<(i?",":"")<<native[i];raw<<"],\"graph_us\":[";for(int i=0;i<9;i++)raw<<(i?",":"")<<captured[i];raw<<"]}\n";raw.flush();
 sort(native.begin(),native.end());sort(captured.begin(),captured.end());cudaEventDestroy(a);cudaEventDestroy(b);return {native[4],captured[4]};
}
void microbench(){
 cudaStream_t st;CK(cudaStreamCreate(&st));auto qs=load<float>("queries.f32",10176*200);auto hx=load<float>("/dev/shm/hbf_gemm25m_base.f32",(12288+512)*200);
 float*x=alloc<float>(hx.size()),*q=alloc<float>(200);CK(cudaMemcpy(x,hx.data(),hx.size()*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(q,qs.data()+80*200,800,cudaMemcpyHostToDevice));K*keys=alloc<K>(20000),*out=alloc<K>(512);
 ofstream f("micro.csv");f<<"pages,stage,native_us,graph_us\n";auto e=bench([&]{empty_kernel<<<1,1,0,st>>>();},st);f<<"0,empty,"<<e.first<<','<<e.second<<'\n';
 for(int pages:{1,4,16,64,256,512,1024,2048,4096}){int n=pages*3;vector<K>prior(256);for(int i=0;i<256;i++){float v=0;for(int d=0;d<200;d++)v+=hx[(n+i)*200+d]*qs[80*200+d];prior[i]=hkey(v,n+i);}CK(cudaMemcpy(keys,prior.data(),2048,cudaMemcpyHostToDevice));
 auto dist=[&]{micro_score<<<(n*32+127)/128,128,0,st>>>(x,q,keys+256,n);};auto merge=[&]{micro_select<<<1,128,0,st>>>(keys,n+256,out,256);};
 for(auto name:{string("distance"),string("frontier"),string("combined")}){auto r=bench([&]{if(name!="frontier")dist();if(name!="distance")merge();},st);f<<pages<<','<<name<<','<<r.first<<','<<r.second<<'\n';}
 dist();merge();CK(cudaStreamSynchronize(st));vector<K>actual(n+256),top(256);CK(cudaMemcpy(actual.data(),keys,actual.size()*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(top.data(),out,2048,cudaMemcpyDeviceToHost));auto sorted=actual;partial_sort(sorted.begin(),sorted.begin()+256,sorted.end(),greater<K>());for(int j=0;j<256;j++)if(sorted[j]!=top[j])throw runtime_error("top256 mismatch");
 double maxerr=0;for(int i=0;i<n;i++){double v=0;for(int d=0;d<200;d++)v+=double(hx[i*200+d])*qs[80*200+d];U bits=actual[256+i]>>32;bits=(bits&0x80000000)?(bits^0x80000000):~bits;float score;memcpy(&score,&bits,4);maxerr=max(maxerr,abs(v-score));if(abs(v-score)>3e-6+abs(v)*2e-5)throw runtime_error("distance mismatch");}cout<<"MICRO "<<pages<<" maxerr "<<maxerr<<endl;
 }
 // Host-visible launch+completion latency is separate from GPU event kernel timings.
 vector<double>wall;for(int i=0;i<101;i++){auto t=Clock::now();empty_kernel<<<1,1,0,st>>>();CK(cudaStreamSynchronize(st));wall.push_back(elapsed(t));}sort(wall.begin(),wall.end());f<<"0,host_empty_sync,"<<wall[50]<<",0\n";
 cudaFree(x);cudaFree(q);cudaFree(keys);cudaFree(out);cudaStreamDestroy(st);
}
Dev setup(){
 string root="/home/kec23008/hbf-blockgraph-2026-11-24/";Dev a{};a.s=alloc<State>(1);a.order=loadgpu<U>(root+"order.u32",N);a.inv=loadgpu<U>(root+"inverse.u32",N);a.queries=loadgpu<float>("queries.f32",10176*200);
 auto x=loadgpu<float>("/dev/shm/hbf_gemm25m_base.f32",(size_t)N*200);auto g=loadgpu<U>(root+"graph.u32",(size_t)N*64);
 a.backing=alloc<unsigned char>((size_t)NP*4096);a.centers=alloc<float>((size_t)NP*200);a.dir=alloc<U>((size_t)NP*32);a.counts=alloc<unsigned short>((size_t)NP*32);
 pack_pages<<<NP,256>>>(x,g,a.order,a.backing,a.centers);build_dir<<<NP,256>>>(g,a.order,a.inv,a.dir,a.counts);CK(cudaDeviceSynchronize());cudaFree(x);cudaFree(g);cout<<"SETUP directory ready"<<endl;
 a.cache=alloc<unsigned char>((size_t)CACHEP*4096);a.seen=alloc<U>(NP);a.slot=alloc<U>(NP);a.expanded=alloc<U>(N);a.pages=alloc<U>(MAXP);a.chosen=alloc<U>(512);a.votes=alloc<K>(NP);a.vtouch=alloc<U>(MAXV);a.vkeys=alloc<K>(MAXV);a.pkeys=alloc<K>(512);a.front=alloc<K>(512);a.keys=alloc<K>(MAXP*3+512);
 CK(cudaMemset(a.seen,0,NP*4));CK(cudaMemset(a.expanded,0,N*4));CK(cudaMemset(a.votes,0,NP*8));return a;
}
struct Part {double gather,compute;int n;};
struct Payload {
 Graph*graph;vector<cudaEvent_t> g0,g1,c0,c1,ready,done;cudaEvent_t fork,begin,end;int tile,cap;
 Payload(Dev a,int capacity,int chunk,cudaStream_t st,cudaStream_t rs):tile(chunk?chunk:capacity),cap(capacity){
 int count=(cap+tile-1)/tile;g0.resize(count);g1.resize(count);c0.resize(count);c1.resize(count);ready.resize(count);done.resize(count);
 for(auto*v:{&g0,&g1,&c0,&c1,&ready,&done})for(auto &e:*v)CK(cudaEventCreate(&e));CK(cudaEventCreate(&fork));CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));
 graph=new Graph([&]{
  CK(cudaEventRecordWithFlags(begin,st,cudaEventRecordExternal));if(chunk){CK(cudaEventRecord(fork,st));CK(cudaStreamWaitEvent(rs,fork));}
  for(int j=0;j<count;j++){
   auto readst=chunk?rs:st;if(chunk&&j>=2)CK(cudaStreamWaitEvent(readst,done[j-2]));CK(cudaEventRecordWithFlags(g0[j],readst,cudaEventRecordExternal));
   gather<<<tile,256,0,readst>>>(a,j*tile,tile);CK(cudaEventRecordWithFlags(g1[j],readst,cudaEventRecordExternal));if(chunk){CK(cudaEventRecord(ready[j],readst));CK(cudaStreamWaitEvent(st,ready[j]));}
   CK(cudaEventRecordWithFlags(c0[j],st,cudaEventRecordExternal));score_pages<<<max(4,(tile*3*32+127)/128),128,0,st>>>(a,j*tile,tile);merge_front<<<1,128,0,st>>>(a,j*tile,tile);CK(cudaEventRecordWithFlags(c1[j],st,cudaEventRecordExternal));if(chunk)CK(cudaEventRecord(done[j],st));
  }
  advance<<<1,1,0,st>>>(a);CK(cudaEventRecordWithFlags(end,st,cudaEventRecordExternal));
 },st);
 }
 void launch(cudaStream_t st){graph->launch(st);}
 vector<Part>parts(int n){vector<Part>v;for(int j=0;j<(int)g0.size();j++)v.push_back({dtime(g0[j],g1[j]),dtime(c0[j],c1[j]),max(0,min(tile,n-j*tile))});return v;}
};
struct Round {int n,nd;double meta,gather,compute,bridge,span;vector<U>pages;vector<Part>parts;};
int main(int argc,char**argv){
 try{CK(cudaSetDevice(0));cout<<fixed<<setprecision(5);string mode=argc>1?argv[1]:"micro";if(mode=="micro"){microbench();return 0;}
 Dev a=setup();cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*host;CK(cudaMallocHost(&host,sizeof(State)));auto gt=load<U>("gt.u32",176*10);
 int epoch=0;ofstream out(mode=="wide_related"?"wide_related_runs.jsonl":"runs.jsonl");vector<tuple<int,int,int>> configs;for(int w:{8,16,32,64})configs.emplace_back(w,0,0);for(int rule:{1,2,3})for(int ex:{16,64})configs.emplace_back(16,ex,rule);
 if(mode=="wide_related"){configs.clear();for(int w:{32,64})for(int rule:{1,2,3})for(int ex:{16,64})configs.emplace_back(w,ex,rule);}
 if(mode=="smoke")configs={{16,0,0},{16,16,1},{16,16,3}};
 cudaEvent_t ev[5];for(auto&e:ev)CK(cudaEventCreate(&e));
 map<pair<int,int>,Payload*>payloads;
 for(int tile:vector<int>{0,512,1024}){
  if(tile==0){for(int cap=16;cap<=8192;cap*=2)payloads[{tile,cap}]=new Payload(a,cap,tile,st,rs);}
  else for(int cap=tile;cap<=8192;cap+=tile)payloads[{tile,cap}]=new Payload(a,cap,tile,st,rs);
 }
 for(int tile:vector<int>{0,512,1024})
 for(int beam:(mode=="smoke"?vector<int>{256}:(mode=="wide_related"?vector<int>{64,128,256}:vector<int>{64,128,256,512})))for(auto config:configs){
 int width=get<0>(config),extra=get<1>(config),rule=get<2>(config);
 Graph meta([&]{prepare<<<1,256,0,st>>>(a);demand<<<(width*64+127)/128,128,0,st>>>(a);if(extra){vote<<<(width*64*32+127)/128,128,0,st>>>(a);vote_keys<<<(width*64*32+127)/128,128,0,st>>>(a);select_pages<<<1,128,0,st>>>(a);if(rule==3){centroid_keys<<<64,128,0,st>>>(a);select_centroid<<<1,128,0,st>>>(a);}append_pages<<<1,256,0,st>>>(a);}else set_demand<<<1,1,0,st>>>(a);},st);
 for(int qi=(mode=="smoke"?48:80);qi<(mode=="smoke"?50:176);qi++){
 // Three paired repeated resident runs; collect phase profile/trace on first only.
 for(int rep=0;rep<(mode=="smoke"?1:3);rep++){
 State init{};init.beam=beam;init.width=width;init.extra=extra;init.rule=rule;init.qi=qi;init.epoch=++epoch;
 vector<Round>rounds;auto start=Clock::now();init_query<<<1,256,0,st>>>(a,init);CK(cudaMemcpyAsync(host,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));double metaus=0,bridgeus=0;
 for(int it=0;it<2048;it++){
  if(host->error)throw runtime_error("GPU error "+to_string(host->error));if(host->done)break;int n=host->npage;if(n>MAXP||host->ncache+n>CACHEP)throw runtime_error("capacity");
  if(n){
   Round rr{};rr.n=n;rr.nd=host->ndemand;rr.meta=metaus;rr.bridge=bridgeus;
   int cap=tile?((n+tile-1)/tile)*tile:16;if(!tile)while(cap<n)cap*=2;auto pg=payloads.at({tile,cap});pg->launch(st);
   if(rep==0){CK(cudaEventSynchronize(pg->end));rr.parts=pg->parts(n);rr.gather=rr.compute=0;for(auto &part:rr.parts){rr.gather+=part.gather;rr.compute+=part.compute;}rr.span=dtime(pg->begin,pg->end);rr.pages.resize(n);CK(cudaMemcpy(rr.pages.data(),a.pages,n*4,cudaMemcpyDeviceToHost));}
   rounds.push_back(move(rr));
  }
  if(rep==0)CK(cudaEventRecord(ev[3],st));meta.launch(st);if(rep==0)CK(cudaEventRecord(ev[4],st));auto bt=Clock::now();CK(cudaMemcpyAsync(host,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));bridgeus=elapsed(bt);if(rep==0)metaus=dtime(ev[3],ev[4]);
  if(it==2047)throw runtime_error("search cap");
 }
 K answer[512];CK(cudaMemcpy(answer,a.front,beam*8,cudaMemcpyDeviceToHost));double wall=elapsed(start);int hit=0;for(int i=0;i<10;i++)for(int j=0;j<10;j++)hit+=(U(~answer[i])==gt[qi*10+j]);
 out<<setprecision(9)<<"{\"tile\":"<<tile<<",\"beam\":"<<beam<<",\"width\":"<<width<<",\"extra\":"<<extra<<",\"rule\":"<<rule<<",\"query\":"<<qi<<",\"rep\":"<<rep<<",\"wall_us\":"<<wall<<",\"recall\":"<<hit/10.<<",\"pages\":"<<host->ncache<<",\"ids\":[";
 for(int i=0;i<10;i++)out<<(i?",":"")<<U(~answer[i]);out<<"],\"rounds\":[";
 for(int i=0;i<(int)rounds.size();i++){auto&r=rounds[i];out<<(i?",":"")<<"{\"n\":"<<r.n<<",\"nd\":"<<r.nd<<",\"meta_us\":"<<r.meta<<",\"gather_us\":"<<r.gather<<",\"compute_us\":"<<r.compute<<",\"bridge_envelope_us\":"<<r.bridge<<",\"span_us\":"<<r.span<<",\"parts\":[";for(int k=0;k<(int)r.parts.size();k++){auto&v=r.parts[k];out<<(k?",":"")<<"{\"n\":"<<v.n<<",\"gather_us\":"<<v.gather<<",\"compute_us\":"<<v.compute<<"}";}out<<"],\"pages\":[";for(int j=0;j<(int)r.pages.size();j++)out<<(j?",":"")<<r.pages[j];out<<"]}";}out<<"]}\n";out.flush();
 }
 }
 cout<<"DONE "<<tile<<' '<<beam<<' '<<width<<' '<<extra<<' '<<rule<<endl;
 }
 }catch(exception&e){cerr<<e.what()<<endl;return 1;}return 0;
}
