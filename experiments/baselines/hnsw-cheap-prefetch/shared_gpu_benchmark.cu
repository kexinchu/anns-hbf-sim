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

__global__ void batch_prepare(int B,const int*tasks,const int*wq,const float*queries,const float*cent,const float*energy,const float*coef,float*lut){
 int task=blockIdx.y,w=tasks[task],qi=wq[w],e=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(e>=2048)return;float z=0;for(int j=lane;j<16;j+=32){float v=queries[qi*128+(e/256)*16+j]-cent[e*16+j];z=fmaf(v,v,z);}for(int d=16;d;d>>=1)z+=__shfl_down_sync(0xffffffff,z,d);if(!lane)lut[qi*2048+e]=coef[0]*z+coef[1]*energy[e]+coef[2]/8;
}
__global__ void batch_score(int B,const int*tasks,const int*wq,const int*ids,const int*qn,const int*counts,const uint8_t*codes,const float*lut,int*out){
 int b=blockIdx.x,w=tasks[b],qi=wq[w],t=threadIdx.x,n=counts[w]-qn[w];int id=t<n?ids[w*40+qn[w]+t]:-1;float s=CUDART_INF_F;if(id>=0){s=0;for(int j=0;j<8;j++)s+=lut[qi*2048+j*256+codes[(size_t)id*8+j]];}
 for(int k=0;k<2;k++){float v=s;int ix=t;for(int d=16;d;d>>=1){float vv=__shfl_down_sync(0xffffffff,v,d);int ii=__shfl_down_sync(0xffffffff,ix,d);if(vv<v||(vv==v&&ii<ix)){v=vv;ix=ii;}}int win=__shfl_sync(0xffffffff,ix,0);float best=__shfl_sync(0xffffffff,v,0);if(t==0)out[b*2+k]=isfinite(best)?ids[w*40+qn[w]+win]:-1;if(t==win)s=CUDART_INF_F;}
}
__global__ void batch_exact(int B,const int*tasks,const int*wq,const int*qn,const int*counts,const float*raw,const float*queries,float*out){
 int b=blockIdx.x,w=tasks[b],qi=wq[w],lane=threadIdx.x%32,warp=threadIdx.x/32,n=counts[w]-qn[w];for(int i=warp;i<n;i+=8){float s=0;for(int j=lane;j<128;j+=32){float v=queries[qi*128+j]-raw[((size_t)w*32+i)*128+j];s=fmaf(v,v,s);}for(int d=16;d;d>>=1)s+=__shfl_down_sync(0xffffffff,s,d);if(!lane)out[b*32+i]=s;}
}
int main(int argc,char**argv){std::string d=argv[1];CU(cudaSetDevice(0));auto h=read<int>(d+"/header.bin"),qo=read<int>(d+"/qoff.bin"),hqn=read<int>(d+"/qn.bin"),hc=read<int>(d+"/counts.bin");int nq=h[0],nw=h[1];std::vector<int>hqi(nw);for(int q=0;q<nq;q++)for(int w=qo[q];w<qo[q+1];w++)hqi[w]=q;
 auto wq=upload(hqi),ids=upload(read<int>(d+"/ids.bin")),qn=upload(hqn),counts=upload(hc);auto queries=upload(read<float>(d+"/queries.bin")),cent=upload(read<float>(d+"/centroids_pq8.bin")),energy=upload(read<float>(d+"/residual_energy_pq8.bin")),coef=upload(read<float>(d+"/query_calibration_pq8.bin")),raw=upload(read<float>(d+"/arrival_raw.bin"));auto codes=upload(read<uint8_t>(d+"/codes_pq8.bin"));float*lut,*exactout,*pollution;int*out;CU(cudaMalloc(&lut,nq*2048*4));CU(cudaMalloc(&exactout,32*32*4));CU(cudaMalloc(&out,32*2*4));CU(cudaMalloc(&pollution,64*1024*1024));CU(cudaMemset(pollution,0,64*1024*1024));
 cudaStream_t streams[32];cudaEvent_t done[32],start,stop;for(int i=0;i<32;i++){CU(cudaStreamCreate(&streams[i]));CU(cudaEventCreate(&done[i]));}CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));FILE*f=fopen("shared_gpu_times.csv","w");fprintf(f,"mode,batch,cache,round,kind,event_us,host_wall_us,vectors\n");
 for(int B:std::vector<int>{1,2,4,8,16,32})for(int cold=0;cold<2;cold++)for(int round=0;round<128;round++){
 std::vector<int>tasks(B);int nvec=0;for(int b=0;b<B;b++){int qi=(round*B+b)%nq,len=qo[qi+1]-qo[qi];int w=qo[qi]+(1+round%(len-1));tasks[b]=w;nvec+=hc[w]-hqn[w];}auto dt=upload(tasks);
 batch_prepare<<<dim3(512,B),128>>>(B,dt,wq,queries,cent,energy,coef,lut);CU(cudaDeviceSynchronize());
 for(int mode=0;mode<2;mode++)for(int kind=0;kind<3;kind++){
 if(cold){flush_cache<<<1024,256>>>(pollution,64*1024*1024/4);CU(cudaDeviceSynchronize());}
 auto wa=std::chrono::steady_clock::now();CU(cudaEventRecord(start));
 if(mode==0){if(kind==0)batch_prepare<<<dim3(512,B),128>>>(B,dt,wq,queries,cent,energy,coef,lut);if(kind==1)batch_score<<<B,32>>>(B,dt,wq,ids,qn,counts,codes,lut,out);if(kind==2)batch_exact<<<B,256>>>(B,dt,wq,qn,counts,raw,queries,exactout);}
 else {for(int b=0;b<B;b++){CU(cudaStreamWaitEvent(streams[b],start));if(kind==0)batch_prepare<<<dim3(512,1),128,0,streams[b]>>>(1,dt+b,wq,queries,cent,energy,coef,lut);if(kind==1)batch_score<<<1,32,0,streams[b]>>>(1,dt+b,wq,ids,qn,counts,codes,lut,out+b*2);if(kind==2)batch_exact<<<1,256,0,streams[b]>>>(1,dt+b,wq,qn,counts,raw,queries,exactout+b*32);CU(cudaEventRecord(done[b],streams[b]));}for(int b=0;b<B;b++)CU(cudaStreamWaitEvent(0,done[b]));}
 CU(cudaEventRecord(stop));CU(cudaEventSynchronize(stop));auto wb=std::chrono::steady_clock::now();float ms;CU(cudaEventElapsedTime(&ms,start,stop));fprintf(f,"%s,%d,%s,%d,%s,%.9f,%.9f,%d\n",mode?"streams":"microbatch",B,cold?"cold":"warm",round,kind==0?"prep":(kind==1?"score":"exact"),ms*1000,std::chrono::duration<double,std::micro>(wb-wa).count(),nvec);
 }CU(cudaFree(dt));
 }fclose(f);CU(cudaDeviceSynchronize());std::vector<int> ho(64);std::vector<float> he(1024),hl(nq*2048);CU(cudaMemcpy(ho.data(),out,64*4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(he.data(),exactout,1024*4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(hl.data(),lut,nq*2048*4,cudaMemcpyDeviceToHost));std::ofstream fo("shared_actual_out.bin",std::ios::binary);fo.write((char*)ho.data(),64*4);std::ofstream fe("shared_actual_exact.bin",std::ios::binary);fe.write((char*)he.data(),1024*4);std::ofstream fl("shared_actual_lut.bin",std::ios::binary);fl.write((char*)hl.data(),nq*2048*4);}
