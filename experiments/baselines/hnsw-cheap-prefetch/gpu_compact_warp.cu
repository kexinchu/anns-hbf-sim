#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#define CU(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
template<class T>std::vector<T> read(const std::string&p){std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f){fprintf(stderr,"missing %s\n",p.c_str());exit(3);}size_t n=f.tellg();std::vector<T> v(n/sizeof(T));f.seekg(0);f.read((char*)v.data(),n);return v;}
template<class T>T*upload(const std::vector<T>&v){T*p;CU(cudaMalloc(&p,v.size()*sizeof(T)));CU(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
__device__ __forceinline__ unsigned long long stamp(){unsigned long long x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x));return x;}
__global__ void scatter(float*base,const int*ids,const float*raw,int n){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<n*128)base[(size_t)ids[k/128]*128+k%128]=raw[k];}
__global__ void flush_cache(float*p,int n){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)p[i]=p[i]+1.f;}
__global__ void prepare(int kind,int d,const float*q,const float*mat,const float*scale,const float*mean,const float*coeff,float*table){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,entry=blockIdx.x*4+warp;float sum=0;
 if(kind!=1){if(entry>=d*256)return;int sub=128/d,j=entry/256;for(int k=lane;k<sub;k+=32){float v=q[j*sub+k]-mat[entry*sub+k];sum=fmaf(v,v,sum);}for(int z=16;z;z>>=1)sum+=__shfl_down_sync(0xffffffff,sum,z);if(!lane)table[entry]=kind==3?coeff[0]*sum+coeff[1]*scale[entry]+coeff[2]/d:sum+(kind==2?scale[entry]:0.f);}
 else{if(entry>=d)return;for(int k=lane;k<128;k+=32)sum=fmaf(q[k]-mean[k],mat[entry*128+k],sum);for(int z=16;z;z>>=1)sum+=__shfl_down_sync(0xffffffff,sum,z);if(!lane)table[entry]=sum;}
}
__device__ int TOPK=1;
__global__ void score_loop(int kind,int d,const uint8_t*codes,const float*scales,float*table,const float*base,const float*q,
 const int*ids,const float*known,const int*counts,const int*qn,const int*rank_map,const int*upper_slots,const int*cache_slots,int upper_count,int begin,int end,int cap,float*times,int*out,unsigned long long*span,const float*mat,const float*mean,const float*coeff,float*preptime,int fused){
 __shared__ unsigned long long prestart;int t=threadIdx.x;
 if(t==0)prestart=stamp();__syncthreads();
 if(fused&&kind<4){
  if(kind!=1){int sub=128/d;for(int e=t;e<d*256;e+=blockDim.x){float v=0;for(int j=0;j<sub;j++){float z=q[(e/256)*sub+j]-mat[e*sub+j];v=fmaf(z,z,v);}table[e]=kind==3?coeff[0]*v+coeff[1]*scales[e]+coeff[2]/d:v+(kind==2?scales[e]:0.f);}}
  else if(t<d){float v=0;for(int j=0;j<128;j++)v=fmaf(q[j]-mean[j],mat[t*128+j],v);table[t]=v;}
 }__syncthreads();if(t==0)*preptime=(fused&&kind<4)?(stamp()-prestart)*.001f:0;
 __shared__ float resident_scores[32];unsigned long long total=stamp();int lane=t%32;
 for(int w=begin;w<end;w++){
  unsigned long long start=stamp();int nq=qn[w],nf=counts[w]-nq;
  if(kind>=4){for(int i=t/32;i<nf;i+=8){int rid=ids[w*40+nq+i],slot=upper_slots[rid];if(slot<0){int rank=rank_map[rid],cs=cache_slots[rank/8];slot=cs<0?-1:upper_count+cs*8+rank%8;}float rs=0;if(slot>=0){for(int j=lane;j<128;j+=32){float z=q[j]-base[(size_t)slot*128+j];rs=fmaf(z,z,rs);}for(int z=16;z;z>>=1)rs+=__shfl_down_sync(0xffffffff,rs,z);}else rs=CUDART_INF_F;if(!lane)resident_scores[i]=rs;}}__syncthreads();
  if(t<32){int id=lane<nf?ids[w*40+nq+lane]:-1;float s=CUDART_INF_F;
  if(id>=0){
   if(kind<4){s=0;for(int j=0;j<d;j++){if(kind==1){float z=table[j]-(int8_t)codes[(size_t)id*d+j]*scales[j];s=fmaf(z,z,s);}else s+=table[j*256+codes[(size_t)id*d+j]];}}
   else {s=resident_scores[lane];}
  }
  float queuebest=CUDART_INF_F;
  if(lane==0&&nq){if(kind>=2)queuebest=known[w*40];else{int qi=ids[w*40];queuebest=0;for(int j=0;j<d;j++){if(kind==1){float z=table[j]-(int8_t)codes[(size_t)qi*d+j]*scales[j];queuebest=fmaf(z,z,queuebest);}else queuebest+=table[j*256+codes[(size_t)qi*d+j]];}}}
  for(int k=0;k<TOPK;k++){float v=s;int ix=lane;for(int delta=16;delta;delta>>=1){float vv=__shfl_down_sync(0xffffffff,v,delta);int ii=__shfl_down_sync(0xffffffff,ix,delta);if(vv<v||(vv==v&&ii<ix)){v=vv;ix=ii;}}int win=__shfl_sync(0xffffffff,ix,0);float best=__shfl_sync(0xffffffff,v,0);if(lane==0){out[w*4+k]=isfinite(best)?ids[w*40+nq+win]:-1;out[w*4+3]=best<queuebest;}if(lane==win)s=CUDART_INF_F;}
  __syncwarp();if(lane==0)times[w]=(stamp()-start)*.001f;}__syncthreads();
 }if(t==0)*span=stamp()-total;
}
__global__ void graph_loop(const int*adj,const uint8_t*upper,const int*rank_map,const int*parents,const int*ids,const int*qn,const int*counts,const int*predicted,int k,int use_prediction,int begin,int end,unsigned*visited,unsigned epoch,float*times,int*unique_counts,unsigned long long*span){
 __shared__ int table[1024];__shared__ int unique;__shared__ unsigned long long start,total;int t=threadIdx.x;if(t==0)total=stamp();__syncthreads();
 for(int w=begin;w<end;w++){
  if(t==0&&parents[w]>=0)visited[parents[w]]=epoch;for(int i=qn[w]+t;i<counts[w];i+=blockDim.x)visited[ids[w*40+i]]=epoch;__syncthreads();
  if(t==0){start=stamp();unique=0;}for(int i=t;i<1024;i+=blockDim.x)table[i]=-1;__syncthreads();
  int pi=t/32,ni=t%32,parent=-1;if(pi<k){if(use_prediction){if(pi<4)parent=predicted[w*4+pi];}else if(pi<qn[w])parent=ids[w*40+pi];}
  if(parent>=0){int node=adj[(size_t)parent*32+ni];if(node>=0&&visited[node]!=epoch&&!upper[node]){int page=rank_map[node]/8,slot=(unsigned(page)*2654435761u)&1023;while(true){int old=atomicCAS(table+slot,-1,page);if(old==-1){atomicAdd(&unique,1);break;}if(old==page)break;slot=(slot+1)&1023;}}}
  __syncthreads();if(t==0){times[w]=(stamp()-start)*.001f;unique_counts[w]=unique;}__syncthreads();
 }
 if(t==0)*span=stamp()-total;
}

int main(int argc,char**argv){
 if(argc<2)return 1;int topk=argc>2?atoi(argv[2]):1;CU(cudaMemcpyToSymbol(TOPK,&topk,sizeof(int)));std::string dir=argv[1];CU(cudaSetDevice(0));cudaDeviceProp prop;CU(cudaGetDeviceProperties(&prop,0));fprintf(stderr,"visible_device0=%s globalmem=%zu L2=%d SM=%d\n",prop.name,prop.totalGlobalMem,prop.l2CacheSize,prop.multiProcessorCount);
 auto h=read<int>(dir+"/header.bin");int nq=h[0],nw=h[1],nr=h[2];auto qoff=read<int>(dir+"/qoff.bin");auto ids=upload(read<int>(dir+"/ids.bin"));auto known=upload(read<float>(dir+"/known.bin"));auto counts=upload(read<int>(dir+"/counts.bin"));auto qn=upload(read<int>(dir+"/qn.bin"));auto qs=upload(read<float>(dir+"/queries.bin"));
 float*base;CU(cudaMalloc(&base,1000000ull*128*4));CU(cudaMemset(base,0,1000000ull*128*4));auto ri=upload(read<int>(dir+"/raw_ids.bin"));auto rv=upload(read<float>(dir+"/raw.bin"));scatter<<<(nr*128+255)/256,256>>>(base,ri,rv,nr);CU(cudaDeviceSynchronize());CU(cudaFree(ri));CU(cudaFree(rv));
 float*preptime;CU(cudaMalloc(&preptime,4));float*table,*times,*pollution;int*out;unsigned long long*span;CU(cudaMalloc(&table,4096*4));CU(cudaMalloc(&times,nw*4));CU(cudaMalloc(&out,nw*4*sizeof(int)));CU(cudaMalloc(&span,8));CU(cudaMalloc(&pollution,64*1024*1024));CU(cudaMemset(pollution,0,64*1024*1024));
 auto mean=upload(read<float>(dir+"/mean_pca.bin"));auto ranks=upload(read<int>(dir+"/rank.bin"));auto upper_slots=upload(read<int>(dir+"/upper_slots.bin"));auto empty_slots=upload(std::vector<int>(125000,-1));int upper_count=read<int>(dir+"/upper_count.bin")[0];cudaEvent_t a,b,c;CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));CU(cudaEventCreate(&c));
 auto adj=upload(read<int>(dir+"/adjacency.bin"));auto upper=upload(read<uint8_t>(dir+"/upper.bin"));auto parents=upload(read<int>(dir+"/parents.bin"));unsigned*visited;CU(cudaMalloc(&visited,1000000*4));CU(cudaMemset(visited,0,1000000*4));int*unique_counts;CU(cudaMalloc(&unique_counts,nw*4));unsigned epoch=0;
 FILE*fg=fopen("gpu_graph_times.csv","w");fprintf(fg,"source,k,mode,rep,wave,inline_graph_us,unique_pages\n");
 FILE*fq=fopen("gpu_query_times.csv","w"),*fw=fopen("gpu_wave_times.csv","w"),*fl=fopen("gpu_launch_times.csv","w");fprintf(fq,"model,mode,rep,query,prep_event_us,loop_event_us,host_wall_us,device_span_us,prep_inline_us\n");fprintf(fw,"model,mode,rep,wave,inline_score_us\n");fprintf(fl,"model,query,wave,event_us,host_wall_us\n");
 std::vector<std::string> names={"compact0","compact8","compact16","compact32"};
 for(auto name:names){bool compact=name.rfind("compact",0)==0;bool exact=compact||name.rfind("exact",0)==0;int kind=compact?5:(exact?4:(name.rfind("pca",0)==0?1:(name.back()=='t'?3:(name.back()=='c'?2:0))));int d=std::stoi(name.substr(compact?7:(exact?5:(kind==1?3:2))));int cap=exact?d:32;float*modelbase=compact?upload(read<float>(dir+"/compact_raw"+std::to_string(d)+".bin")):base;int*modelslots=compact?upload(read<int>(dir+"/compact_slots"+std::to_string(d)+".bin")):empty_slots;std::string asset=name;if(kind==2||kind==3)asset.pop_back();
  std::vector<uint8_t> hc=exact?std::vector<uint8_t>(4,0):read<uint8_t>(dir+"/codes_"+asset+".bin");auto codes=upload(hc);std::vector<float> hm=exact?std::vector<float>(4,0):read<float>(dir+(kind==1?"/basis_":"/centroids_")+asset+".bin");auto mat=upload(hm);std::vector<float> hs(kind==1?d:std::max(1,d*256),1.f);if(kind==1)hs=read<float>(dir+"/scales_"+asset+".bin");if(kind==2||kind==3)hs=read<float>(dir+"/residual_energy_"+asset+".bin");auto scale=upload(hs);auto co=upload(kind==3?read<float>(dir+"/query_calibration_"+asset+".bin"):std::vector<float>{1,1,0});
  for(int mode=0;mode<2;mode++)for(int rep=0;rep<(mode?1:3);rep++){
   for(int qi=0;qi<nq;qi++){
    if(mode){flush_cache<<<1024,256>>>(pollution,64*1024*1024/4);CU(cudaDeviceSynchronize());}
    auto wa=std::chrono::steady_clock::now();CU(cudaEventRecord(a));if(!exact)prepare<<<((kind==1?d:d*256)+3)/4,128>>>(kind,d,qs+qi*128,mat,scale,mean,co,table);CU(cudaEventRecord(b));
    score_loop<<<1,256>>>(kind,d,codes,scale,table,modelbase,qs+qi*128,ids,known,counts,qn,ranks,upper_slots,modelslots,upper_count,qoff[qi],qoff[qi+1],cap,times,out,span,mat,mean,co,preptime,1);CU(cudaEventRecord(c));CU(cudaEventSynchronize(c));auto wb=std::chrono::steady_clock::now();float prep,loop;CU(cudaEventElapsedTime(&prep,a,b));CU(cudaEventElapsedTime(&loop,b,c));unsigned long long ns;float prepinline;CU(cudaMemcpy(&prepinline,preptime,4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(&ns,span,8,cudaMemcpyDeviceToHost));fprintf(fq,"%s,%s,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f\n",name.c_str(),mode?"cold":"warm",rep,qi,prep*1000,loop*1000,std::chrono::duration<double,std::micro>(wb-wa).count(),ns*.001,prepinline);
   }
   std::vector<float> ht(nw);CU(cudaMemcpy(ht.data(),times,nw*4,cudaMemcpyDeviceToHost));for(int w=0;w<nw;w++)fprintf(fw,"%s,%s,%d,%d,%.9f\n",name.c_str(),mode?"cold":"warm",rep,w,ht[w]);
  }
  // Actual separate launch per frontier, single query at a time; no batch QPS claim.
  for(int qi=0;qi<std::min(32,nq);qi++){
   if(!exact)prepare<<<((kind==1?d:d*256)+3)/4,128>>>(kind,d,qs+qi*128,mat,scale,mean,co,table);CU(cudaDeviceSynchronize());
   for(int w=qoff[qi];w<qoff[qi+1];w++){auto wa=std::chrono::steady_clock::now();CU(cudaEventRecord(a));score_loop<<<1,256>>>(kind,d,codes,scale,table,modelbase,qs+qi*128,ids,known,counts,qn,ranks,upper_slots,modelslots,upper_count,w,w+1,cap,times,out,span,mat,mean,co,preptime,0);CU(cudaEventRecord(b));CU(cudaEventSynchronize(b));auto wb=std::chrono::steady_clock::now();float ms;CU(cudaEventElapsedTime(&ms,a,b));fprintf(fl,"%s,%d,%d,%.9f,%.9f\n",name.c_str(),qi,w,ms*1000,std::chrono::duration<double,std::micro>(wb-wa).count());}
  }
  if(false)for(int source=0;source<2;source++)for(int k:std::vector<int>{1,2,4,8}){if(source&&k>4)continue;for(int mode=0;mode<2;mode++)for(int rep=0;rep<(mode?1:3);rep++){
   for(int qi=0;qi<nq;qi++){if(mode){flush_cache<<<1024,256>>>(pollution,64*1024*1024/4);CU(cudaDeviceSynchronize());}graph_loop<<<1,256>>>(adj,upper,ranks,parents,ids,qn,counts,out,k,source,qoff[qi],qoff[qi+1],visited,++epoch,times,unique_counts,span);CU(cudaDeviceSynchronize());}
   std::vector<float> gt(nw);std::vector<int> gc(nw);CU(cudaMemcpy(gt.data(),times,nw*4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(gc.data(),unique_counts,nw*4,cudaMemcpyDeviceToHost));for(int w=0;w<nw;w++)fprintf(fg,"%s,%d,%s,%d,%d,%.9f,%d\n",source?"pq16t_top":"ordinary",k,mode?"cold":"warm",rep,w,gt[w],gc[w]);fflush(fg);
  }}
  // Export the measured kernel's predictions for full validation cross-check.
  std::vector<int> ho(nw*4);CU(cudaMemcpy(ho.data(),out,nw*4*4,cudaMemcpyDeviceToHost));std::ofstream f("gpu_predictions_"+name+".bin",std::ios::binary);f.write((char*)ho.data(),ho.size()*4);
  CU(cudaFree(codes));CU(cudaFree(mat));CU(cudaFree(scale));CU(cudaFree(co));if(compact){CU(cudaFree(modelbase));CU(cudaFree(modelslots));}fflush(fq);fflush(fw);fflush(fl);fprintf(stderr,"finished %s\n",name.c_str());
 }
 fclose(fq);fclose(fw);fclose(fl);fclose(fg);CU(cudaDeviceSynchronize());return 0;
}
