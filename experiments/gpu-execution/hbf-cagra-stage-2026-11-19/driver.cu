#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <memory>
#include <cstring>
#include <algorithm>
#include <sstream>
using Clock=std::chrono::steady_clock;using namespace cuvs::neighbors;
#define CK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(std::string(#x)+":"+cudaGetErrorString(e));}while(0)
#include "probe.cuh"
#include "selector.cuh"
static double now(){return std::chrono::duration<double,std::micro>(Clock::now().time_since_epoch()).count();}
template<class T> std::vector<T> read(std::string p,size_t n,size_t skip=0){std::vector<T>a(n);std::ifstream f(p,std::ios::binary);f.seekg(skip);f.read((char*)a.data(),n*sizeof(T));if(!f)throw std::runtime_error("read "+p);return a;}
struct Slot{
 int B;void* probe_descriptor=nullptr;SelectionInput selection;cudaStream_t stream;cudaEvent_t done; std::unique_ptr<raft::resources> res=std::make_unique<raft::resources>();float *hq,*dq,*dd;uint32_t *ho,*dn;cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;int start=-1;double submit=0;
 Slot(int b):B(b){CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));raft::resource::set_cuda_stream(*res,rmm::cuda_stream_view(stream));CK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));CK(cudaMallocHost(&hq,B*200*4));CK(cudaMallocHost(&ho,B*10*4));CK(cudaMalloc(&dq,B*200*4));CK(cudaMalloc(&dn,B*10*4));CK(cudaMalloc(&dd,B*10*4));}
 ~Slot(){if(selection.device_scores)cudaFree(selection.device_scores);if(selection.device_ids)cudaFree(selection.device_ids);if(selection.host_scores)cudaFreeHost(selection.host_scores);if(selection.host_ids)cudaFreeHost(selection.host_ids);if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);cudaStreamSynchronize(stream);cudaFree(dq);cudaFree(dn);cudaFree(dd);cudaFreeHost(hq);cudaFreeHost(ho);cudaEventDestroy(done);res.reset();if(probe_descriptor)release_probe(probe_descriptor);cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}
};
void search(Slot&s,cagra::index<float,uint32_t>&idx,cagra::search_params const&p){cagra::search(*s.res,p,idx,raft::make_device_matrix_view<const float,int64_t>(s.dq,s.B,200),raft::make_device_matrix_view<uint32_t,int64_t>(s.dn,s.B,10),raft::make_device_matrix_view<float,int64_t>(s.dd,s.B,10));}
void chain(Slot&s,cagra::index<float,uint32_t>&idx,cagra::search_params const&p){CK(cudaMemcpyAsync(s.dq,s.hq,s.B*200*4,cudaMemcpyHostToDevice,s.stream));search(s,idx,p);CK(cudaMemcpyAsync(s.ho,s.dn,s.B*10*4,cudaMemcpyDeviceToHost,s.stream));}
cagra::search_params params(int algo,int itop,int width){cagra::search_params p;p.algo=(cagra::search_algo)algo;p.itopk_size=itop;p.search_width=width;p.persistent=false;return p;}
struct Quality{double recall=0,good=0;};
Quality quality(std::vector<uint32_t>const&a,std::vector<int64_t>const&gt){int n=a.size()/10;double sum=0,good=0;for(int i=0;i<n;i++){int h=0;for(int j=0;j<10;j++)for(int k=0;k<10;k++)if(a[i*10+j]==gt[i*10+k]){h++;break;}sum+=h/10.;good+=h>=9;}return{sum/n,good/n};}
struct Result{std::vector<uint32_t> ans;std::vector<double> latency,submit_delay,service;double elapsed;};
Result serve(cagra::index<float,uint32_t>&idx,std::vector<float>const&q,cagra::search_params p,int B,int inflight,bool graph,double gap,std::string label,bool trace){
 int N=q.size()/200;Result r;r.ans.resize(N*10);r.latency.resize(N);r.submit_delay.resize(N);r.service.resize(N);std::vector<std::unique_ptr<Slot>> slots;
 for(int i=0;i<inflight;i++){slots.emplace_back(new Slot(B));auto&s=*slots.back();std::memcpy(s.hq,q.data(),B*200*4);chain(s,idx,p);CK(cudaStreamSynchronize(s.stream));
  if(graph){CK(cudaStreamBeginCapture(s.stream,cudaStreamCaptureModeRelaxed));chain(s,idx,p);CK(cudaStreamEndCapture(s.stream,&s.graph));s.probe_descriptor=patch_search(s.graph);s.selection=configure_selection(s.graph,B,getenv("SMALL_TOPK")!=nullptr);CK(cudaGraphInstantiate(&s.exec,s.graph,0));CK(cudaGraphLaunch(s.exec,s.stream));CK(cudaStreamSynchronize(s.stream));}
 }
 // Launch/capture/startup excluded; changing query payload, queueing and completion included.
 if(trace)CK(cudaProfilerStart());nvtxRangePushA(label.c_str());double origin=now();int next=0,completed=0;
 while(completed<N){double t=now();
  for(int k=0;k<inflight;k++){auto&s=*slots[k];
   if(s.start>=0){auto status=cudaEventQuery(s.done);if(status==cudaSuccess){double end=now();int start=s.start;nvtxRangePushA(("complete q="+std::to_string(start)).c_str());if(getenv("CHECK_SELECTOR"))check_selection(s.selection,B,s.ho);std::copy(s.ho,s.ho+B*10,r.ans.begin()+start*10);for(int j=0;j<B;j++){r.latency[start+j]=end-(origin+(start+j)*gap);r.submit_delay[start+j]=s.submit-(origin+(start+j)*gap);r.service[start+j]=end-s.submit;}s.start=-1;completed+=B;nvtxRangePop();}else if(status!=cudaErrorNotReady)CK(status);}
   if(s.start<0&&next<N&&t>=origin+(next+B-1)*gap){s.start=next;next+=B;nvtxRangePushA(("submit q="+std::to_string(s.start)+" slot="+std::to_string(k)).c_str());s.submit=now();std::memcpy(s.hq,q.data()+s.start*200,B*200*4);if(graph)CK(cudaGraphLaunch(s.exec,s.stream));else chain(s,idx,p);CK(cudaEventRecord(s.done,s.stream));nvtxRangePop();}
  }
 }
 r.elapsed=now()-origin;nvtxRangePop();if(trace)CK(cudaProfilerStop());CK(cudaDeviceSynchronize());return r;
}
int main(int argc,char**argv){try{
 std::string mode=argc>1?argv[1]:"calibrate";rmm::mr::cuda_async_memory_resource mr;rmm::mr::set_current_device_resource(&mr);raft::resources res;
 auto base=read<float>("/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin",10000000ULL*200,8);auto gr=read<uint32_t>("graph.u32",10000000ULL*64);float*dx;uint32_t*dg;CK(cudaMalloc(&dx,base.size()*4));CK(cudaMalloc(&dg,gr.size()*4));CK(cudaMemcpy(dx,base.data(),base.size()*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dg,gr.data(),gr.size()*4,cudaMemcpyHostToDevice));base.clear();base.shrink_to_fit();gr.clear();gr.shrink_to_fit();
 cagra::index<float,uint32_t> idx(res,cuvs::distance::DistanceType::InnerProduct,raft::make_device_matrix_view<const float,int64_t>(dx,10000000,200),raft::make_device_matrix_view<const uint32_t,int64_t>(dg,10000000,64));std::cerr<<"index loaded\n";
 if(mode=="verify_cache"){
  auto q=read<float>("test.f32",2048*200);auto gt=read<int64_t>("test_gt.i64",2048*10);setenv("SMALL_TOPK","1",1);setenv("SEARCH_VARIANT","cache_verify",1);
  for(int B:{1,32,2048}){auto r=serve(idx,q,params(1,256,1),B,1,true,0,"verify_cache",false);auto z=quality(r.ans,gt);unsigned long long hits,bad;CK(cudaMemcpyFromSymbol(&hits,cache_hits,8));CK(cudaMemcpyFromSymbol(&bad,cache_mismatches,8));std::cerr<<"verify B="<<B<<" hits="<<hits<<" mismatches="<<bad<<" recall="<<z.recall<<" good="<<z.good<<"\n";if(bad||z.recall<.95||z.good<.90)throw std::runtime_error("cache verification failed");}
 }else if(mode=="cachepairs"){
  auto q=read<float>("test.f32",2048*200);auto gt=read<int64_t>("test_gt.i64",2048*10);setenv("SMALL_TOPK","1",1);unsetenv("SEARCH_VARIANT");
  for(int warm=0;warm<3;warm++)serve(idx,q,params(1,256,1),32,2,true,0,"warm",false);
  for(double gap:{0.,100.})for(int rep=0;rep<5;rep++)for(int cfg=0;cfg<3;cfg++)for(int order=0;order<3;order++){
   int which=(order+rep)%3,B=cfg==0?1:(cfg==1?32:2048),con=cfg==0?8:(cfg==1?2:1);std::string v=which==0?"native":(which==1?"plain":"cache");if(which==0)unsetenv("SEARCH_VARIANT");else setenv("SEARCH_VARIANT",v.c_str(),1);
   std::string label="pair_b"+std::to_string(B)+"_a"+std::to_string((int)gap)+"_"+v+"_r"+std::to_string(rep);auto r=serve(idx,q,params(1,256,1),B,con,true,gap,label,false);auto z=quality(r.ans,gt);if(z.recall<.95||z.good<.90)throw std::runtime_error("quality gate failed");
   std::ofstream f(label+".csv");f<<"query,latency_us,service_us,elapsed_us,recall,good\n";for(int j=0;j<2048;j++)f<<j<<","<<r.latency[j]<<","<<r.service[j]<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";std::ofstream a(label+".u32",std::ios::binary);a.write((char*)r.ans.data(),r.ans.size()*4);
   size_t free,total;CK(cudaMemGetInfo(&free,&total));std::cerr<<label<<" us="<<r.elapsed<<" recall="<<z.recall<<" good="<<z.good<<" bytes="<<total-free<<"\n";if(total-free>32ULL*1024*1024*1024)throw std::runtime_error("memory budget exceeded");
  }
 }else if(mode=="diag"){
  auto allq=read<float>("test.f32",2048*200);auto allgt=read<int64_t>("test_gt.i64",2048*10);std::ofstream f("diagnostics.csv");f<<"B,offset,variant,repeat,elapsed_us,recall,good\n";setenv("SMALL_TOPK","1",1);
  for(int B:{1,32,2048})for(int off:std::vector<int>(B==2048?std::vector<int>{0}:std::vector<int>{0,256,1024})){
   std::vector<float> q(allq.begin()+off*200,allq.begin()+(off+B)*200);std::vector<int64_t> gt(allgt.begin()+off*10,allgt.begin()+(off+B)*10);
   for(std::string variant:{"native","plain","stage","traffic"}){if(variant=="native")unsetenv("SEARCH_VARIANT");else setenv("SEARCH_VARIANT",variant.c_str(),1);int reps=variant=="traffic"?1:3;
    for(int rep=0;rep<reps;rep++){auto label="diag_b"+std::to_string(B)+"_o"+std::to_string(off)+"_"+variant+"_r"+std::to_string(rep);auto r=serve(idx,q,params(1,256,1),B,1,true,0,label,false);auto z=quality(r.ans,gt);f<<B<<","<<off<<","<<variant<<","<<rep<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";f.flush();dump_probe(label,B,variant);std::ofstream ans(label+".u32",std::ios::binary);ans.write((char*)r.ans.data(),r.ans.size()*4);std::cerr<<label<<" us="<<r.elapsed<<" recall="<<z.recall<<"\n";}
   }
  }
 }else if(mode=="calibrate"){
  auto q=read<float>("validation.f32",1024*200);auto gt=read<int64_t>("validation_gt.i64",1024*10);std::ofstream f("calibration.csv");f<<"algo,B,itop,width,elapsed_us,recall,good\n";
  for(int a:{0,1,100})for(int B:{1,32})for(int it:{64,128,256,512})for(int width:{1,2}){auto p=params(a,it,width);auto r=serve(idx,q,p,B,1,false,0,"calibration",false);auto z=quality(r.ans,gt);f<<a<<","<<B<<","<<it<<","<<width<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";f.flush();std::cerr<<a<<" "<<B<<" "<<it<<" "<<width<<" "<<z.recall<<"\n";}
 }else if(mode=="paired"){
  auto q=read<float>("test.f32",2048*200);auto gt=read<int64_t>("test_gt.i64",2048*10);unsetenv("CHECK_SELECTOR");
  for(double gap:{0.,100.,500.})for(int rep=0;rep<5;rep++)for(int cfg=0;cfg<3;cfg++)for(int order=0;order<2;order++){
   int small=(order+rep)%2,B=cfg==0?1:32,inflight=cfg==0?8:(cfg==1?1:2);if(small)setenv("SMALL_TOPK","1",1);else unsetenv("SMALL_TOPK");
   auto label="paired_b"+std::to_string(B)+"_c"+std::to_string(inflight)+"_a"+std::to_string((int)gap)+"_s"+std::to_string(small)+"_r"+std::to_string(rep);
   auto r=serve(idx,q,params(1,256,1),B,inflight,true,gap,label,false);auto z=quality(r.ans,gt);if(z.recall<.95||z.good<.90)throw std::runtime_error("quality gate failed");
   std::ofstream f(label+".csv");f<<"query,latency_us,service_us,elapsed_us,recall,good\n";for(int j=0;j<2048;j++)f<<j<<","<<r.latency[j]<<","<<r.service[j]<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";
   std::ofstream a(label+".u32",std::ios::binary);a.write((char*)r.ans.data(),r.ans.size()*4);
   size_t free,total;CK(cudaMemGetInfo(&free,&total));uint64_t reserved=0,graphhigh=0;CK(cudaMemPoolGetAttribute(mr.pool_handle(),cudaMemPoolAttrReservedMemHigh,&reserved));CK(cudaDeviceGetGraphMemAttribute(0,cudaGraphMemAttrReservedMemHigh,&graphhigh));
   std::cerr<<label<<" us="<<r.elapsed<<" recall="<<z.recall<<" good="<<z.good<<" bytes="<<total-free<<" pool_high="<<reserved<<" graph_high="<<graphhigh<<"\n";
   if(total-free>32ULL*1024*1024*1024||10560000000ULL+reserved+graphhigh>32ULL*1024*1024*1024)throw std::runtime_error("memory budget exceeded");
  }
 }else if(mode=="suite"){
  auto q=read<float>("test.f32",2048*200);auto gt=read<int64_t>("test_gt.i64",2048*10);
  struct Config{int B,inflight,graph;};
  std::vector<Config> configs={{1,1,0},{1,1,1},{1,8,0},{1,8,1},{32,1,0},{32,1,1},{32,2,0},{32,2,1}};
  for(double gap:{0.,100.,500.})for(int rep=0;rep<3;rep++)for(int ci=0;ci<(int)configs.size();ci++){
   auto c=configs[(ci+rep*3)%configs.size()];int it=256,width=1;
   std::string label="b"+std::to_string(c.B)+"_c"+std::to_string(c.inflight)+"_g"+std::to_string(c.graph)+"_a"+std::to_string((int)gap);
   auto r=serve(idx,q,params(1,it,width),c.B,c.inflight,c.graph,gap,label,false);auto z=quality(r.ans,gt);
   std::ofstream f(label+"_r"+std::to_string(rep)+".csv");f<<"repeat,query,latency_us,submit_delay_us,service_us,elapsed_us,recall,good\n";
   for(int j=0;j<2048;j++)f<<rep<<","<<j<<","<<r.latency[j]<<","<<r.submit_delay[j]<<","<<r.service[j]<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";
   std::ofstream a(label+"_r"+std::to_string(rep)+".u32",std::ios::binary);a.write((char*)r.ans.data(),r.ans.size()*4);
   size_t free,total;CK(cudaMemGetInfo(&free,&total));std::cerr<<label<<" "<<rep<<" us="<<r.elapsed<<" recall="<<z.recall<<" good="<<z.good<<" bytes="<<total-free<<"\n";
   if(z.recall<.95||z.good<.90)throw std::runtime_error("quality gate failed");if(total-free>32ULL*1024*1024*1024)throw std::runtime_error("memory budget exceeded");
  }
 }else{
  int algo=std::stoi(argv[2]),B=std::stoi(argv[3]),it=std::stoi(argv[4]),width=std::stoi(argv[5]),inflight=std::stoi(argv[6]),graph=std::stoi(argv[7]);double gap=std::stod(argv[8]);std::string label=argv[9];int reps=mode=="trace"?1:3;
  auto q=read<float>("test.f32",2048*200);auto gt=read<int64_t>("test_gt.i64",2048*10);auto p=params(algo,it,width);
  std::ofstream f(label+".csv");f<<"repeat,query,latency_us,submit_delay_us,service_us,elapsed_us,recall,good\n";
  for(int rep=0;rep<reps;rep++){auto r=serve(idx,q,p,B,inflight,graph,gap,label,mode=="trace");auto z=quality(r.ans,gt);if(z.recall<.95||z.good<.90)throw std::runtime_error("quality gate failed");for(int j=0;j<2048;j++)f<<rep<<","<<j<<","<<r.latency[j]<<","<<r.submit_delay[j]<<","<<r.service[j]<<","<<r.elapsed<<","<<z.recall<<","<<z.good<<"\n";std::ofstream a(label+"_r"+std::to_string(rep)+".u32",std::ios::binary);a.write((char*)r.ans.data(),r.ans.size()*4);std::cerr<<label<<" "<<rep<<" us="<<r.elapsed<<" recall="<<z.recall<<"\n";}
 }
 size_t free,total;CK(cudaMemGetInfo(&free,&total));std::cerr<<"device_used_bytes "<<total-free<<"\n";if(total-free>32ULL*1024*1024*1024)throw std::runtime_error("memory budget exceeded");return 0;
 }catch(std::exception const&e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}}
