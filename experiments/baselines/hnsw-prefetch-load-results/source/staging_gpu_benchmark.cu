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

__global__ void stage_copy(const float*src,int nv,float*stage,const float*queries,float*dist,int round,int fused){int b=blockIdx.x,l=threadIdx.x%32,w=threadIdx.x/32;for(int i=w;i<32;i+=8){int slot=((round*32+b)*1009+i*7919)%nv;float sum=0;for(int j=l;j<128;j+=32){float v=src[(size_t)slot*128+j];stage[((size_t)b*32+i)*128+j]=v;float z=v-queries[((round*32+b)%256)*128+j];if(fused)sum=fmaf(z,z,sum);}if(fused){for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);if(!l)dist[b*32+i]=sum;}}}
int main(int argc,char**argv){CU(cudaSetDevice(0));std::string dir=argv[1];auto hs=read<float>(dir+"/compact_raw16.bin");int nv=hs.size()/128;auto src=upload(hs),q=upload(read<float>(dir+"/queries.bin"));float*stage,*dist,*flush;CU(cudaMalloc(&stage,32*32*128*4));CU(cudaMalloc(&dist,32*32*4));CU(cudaMalloc(&flush,64*1024*1024));CU(cudaMemset(flush,0,64*1024*1024));cudaEvent_t a,b;CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));FILE*f=fopen("staging_gpu_times.csv","w");fprintf(f,"batch,cache,kind,round,event_us,host_wall_us,read_bytes,write_bytes\n");
for(int B:std::vector<int>{1,2,4,8,16,32})for(int cold=0;cold<2;cold++)for(int fused=0;fused<2;fused++)for(int round=0;round<128;round++){if(cold){flush_cache<<<1024,256>>>(flush,64*1024*1024/4);CU(cudaDeviceSynchronize());}auto t=std::chrono::steady_clock::now();CU(cudaEventRecord(a));stage_copy<<<B,256>>>(src,nv,stage,q,dist,round,fused);CU(cudaEventRecord(b));CU(cudaEventSynchronize(b));float ms;CU(cudaEventElapsedTime(&ms,a,b));auto end=std::chrono::steady_clock::now();fprintf(f,"%d,%s,%s,%d,%.9f,%.9f,%d,%d\n",B,cold?"cold":"warm",fused?"copy_exact":"copy",round,ms*1000,std::chrono::duration<double,std::micro>(end-t).count(),B*32*512,B*32*512);}
fclose(f);std::vector<float>out(32*32*128),ds(32*32);CU(cudaMemcpy(out.data(),stage,out.size()*4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(ds.data(),dist,ds.size()*4,cudaMemcpyDeviceToHost));std::ofstream o("staging_output.bin",std::ios::binary);o.write((char*)out.data(),out.size()*4);std::ofstream v("staging_distance.bin",std::ios::binary);v.write((char*)ds.data(),ds.size()*4);}
