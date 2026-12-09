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
 if(t>=32)return;unsigned long long total=stamp();int lane=t;
 for(int w=begin;w<end;w++){
  unsigned long long start=stamp();int nq=qn[w],nf=counts[w]-nq;int id=lane<nf?ids[w*40+nq+lane]:-1;float s=CUDART_INF_F;
  if(id>=0){
   if(kind<4){s=0;for(int j=0;j<d;j++){if(kind==1){float z=table[j]-(int8_t)codes[(size_t)id*d+j]*scales[j];s=fmaf(z,z,s);}else s+=table[j*256+codes[(size_t)id*d+j]];}}
   else {int slot=upper_slots[id];if(slot<0){int rank=rank_map[id],cs=cache_slots[rank/8];slot=cs<0?-1:upper_count+cs*8+rank%8;}if(slot>=0){s=0;for(int j=0;j<128;j++){float z=q[j]-base[(size_t)slot*128+j];s=fmaf(z,z,s);}}}
  }
  float queuebest=CUDART_INF_F;
  if(lane==0&&nq){if(kind>=2)queuebest=known[w*40];else{int qi=ids[w*40];queuebest=0;for(int j=0;j<d;j++){if(kind==1){float z=table[j]-(int8_t)codes[(size_t)qi*d+j]*scales[j];queuebest=fmaf(z,z,queuebest);}else queuebest+=table[j*256+codes[(size_t)qi*d+j]];}}}
  for(int k=0;k<TOPK;k++){float v=s;int ix=lane;for(int delta=16;delta;delta>>=1){float vv=__shfl_down_sync(0xffffffff,v,delta);int ii=__shfl_down_sync(0xffffffff,ix,delta);if(vv<v||(vv==v&&ii<ix)){v=vv;ix=ii;}}int win=__shfl_sync(0xffffffff,ix,0);float best=__shfl_sync(0xffffffff,v,0);if(lane==0){out[w*4+k]=isfinite(best)?ids[w*40+nq+win]:-1;out[w*4+3]=best<queuebest;}if(lane==win)s=CUDART_INF_F;}
  __syncwarp();if(lane==0)times[w]=(stamp()-start)*.001f;
 }if(lane==0)*span=stamp()-total;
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


__global__ void distances(const float*raw,const float*q,const int*counts,const int*qn,int begin,int end,int cap,float*times,float*out){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;__shared__ unsigned long long st;
 for(int w=begin;w<end;w++){if(!threadIdx.x)st=stamp();__syncthreads();int n=min(cap,counts[w]-qn[w]);
 for(int i=warp;i<n;i+=8){float s=0;for(int j=lane;j<128;j+=32){float z=q[j]-raw[((size_t)w*32+i)*128+j];s=fmaf(z,z,s);}for(int d=16;d;d>>=1)s+=__shfl_down_sync(0xffffffff,s,d);if(!lane)out[w*32+i]=s;}
 __syncthreads();if(!threadIdx.x)times[w]=(stamp()-st)*.001f;__syncthreads();}
}
int main(int argc,char**argv){std::string p=argv[1];CU(cudaSetDevice(0));auto h=read<int>(p+"/header.bin"),off=read<int>(p+"/qoff.bin"),hc=read<int>(p+"/counts.bin"),hq=read<int>(p+"/qn.bin");auto c=upload(hc),qn=upload(hq);auto qs=upload(read<float>(p+"/queries.bin")),raw=upload(read<float>(p+"/arrival_raw.bin"));float*ts,*out;CU(cudaMalloc(&ts,h[1]*4));CU(cudaMalloc(&out,h[1]*32*4));FILE*f=fopen("common_exact.csv","w");fprintf(f,"rep,cap,wave,count,us\n");for(int rep=0;rep<3;rep++)for(int cap:std::vector<int>{0,1,2,4,8,12,16,24,32}){for(int qi=0;qi<h[0];qi++)distances<<<1,256>>>(raw,qs+qi*128,c,qn,off[qi],off[qi+1],cap,ts,out);CU(cudaDeviceSynchronize());std::vector<float>t(h[1]);CU(cudaMemcpy(t.data(),ts,h[1]*4,cudaMemcpyDeviceToHost));for(int w=0;w<h[1];w++)fprintf(f,"%d,%d,%d,%d,%.9f\n",rep,cap,w,std::min(cap,hc[w]-hq[w]),t[w]);}fclose(f);}
