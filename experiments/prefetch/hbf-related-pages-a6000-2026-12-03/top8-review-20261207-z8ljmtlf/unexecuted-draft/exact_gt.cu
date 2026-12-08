#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <fstream>
#include <iostream>
#include <vector>
using U=unsigned;using K=unsigned long long;constexpr int N=10000000,D=200;
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<std::endl;exit(2);}}while(0)
__global__ void score(const float*x,const float*q,K*out){int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=N)return;float z=0;for(int d=l;d<D;d+=32)z+=x[(size_t)v*D+d]*q[d];for(int o=16;o;o/=2)z+=__shfl_down_sync(0xffffffff,z,o);if(!l){U b=__float_as_uint(z);b=(b&0x80000000u)?~b:b^0x80000000u;out[v]=(K(b)<<32)|U(~v);}}
int main(){std::vector<float>h((size_t)N*D),qs(10176*D);std::ifstream("/dev/shm/hbf_gemm25m_base.f32",std::ios::binary).read((char*)h.data(),h.size()*4);std::ifstream("queries.f32",std::ios::binary).read((char*)qs.data(),qs.size()*4);float*x,*q;K*a,*b;CK(cudaMalloc(&x,h.size()*4));CK(cudaMalloc(&q,D*4));CK(cudaMalloc(&a,N*8));CK(cudaMalloc(&b,N*8));CK(cudaMemcpy(x,h.data(),h.size()*4,cudaMemcpyHostToDevice));size_t bytes=0;cub::DeviceRadixSort::SortKeysDescending(nullptr,bytes,a,b,N);void*tmp;CK(cudaMalloc(&tmp,bytes));std::vector<U>gt(101760,0xffffffff);std::ifstream("/dev/shm/hbf-page-paths-10k-v21-20261207/gt.u32",std::ios::binary).read((char*)(gt.data()+100000),1760*4);
 for(int qi=5000;qi<5032;qi++){CK(cudaMemcpy(q,qs.data()+qi*D,D*4,cudaMemcpyHostToDevice));score<<<(N*32+255)/256,256>>>(x,q,a);CK(cudaGetLastError());CK(cub::DeviceRadixSort::SortKeysDescending(tmp,bytes,a,b,N));K top[10];CK(cudaMemcpy(top,b,80,cudaMemcpyDeviceToHost));for(int j=0;j<10;j++)gt[qi*10+j]=U(~top[j]);std::cout<<"GT "<<qi<<std::endl;}
 std::ofstream("gt.u32",std::ios::binary).write((char*)gt.data(),gt.size()*4);
}
