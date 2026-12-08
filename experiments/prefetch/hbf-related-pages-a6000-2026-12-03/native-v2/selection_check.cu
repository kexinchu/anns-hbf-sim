#include "kernels.cuh"
#include <algorithm>
#include <random>
#include <vector>
#include <iostream>
int main(){cudaSetDevice(0);K *in,*out;cudaMalloc(&in,600000*8);cudaMalloc(&out,512*8);std::mt19937 rng(20261203);int cases=0;
 for(int cap:{16,32,64,128,256,512})for(int n:{0,1,15,48,255,256,257,511,512,513,1024,5000,50000}){
  std::vector<K>x(n),got(cap),ref(cap,0);for(int i=0;i<n;i++)x[i]=(K(rng()%16+1)<<32)|unsigned(~i); // adversarial tied scores, unique ID
  if(n)cudaMemcpy(in,x.data(),n*8,cudaMemcpyHostToDevice);micro_select<<<1,128>>>(in,n,out,cap);auto e=cudaDeviceSynchronize();if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e);return 2;}
  cudaMemcpy(got.data(),out,cap*8,cudaMemcpyDeviceToHost);std::sort(x.begin(),x.end(),std::greater<K>());for(int i=0;i<std::min(n,cap);i++)ref[i]=x[i];if(got!=ref){std::cerr<<"MISMATCH "<<cap<<" "<<n;return 1;}cases++;
 }
 std::cout<<"PASS "<<cases<<" exact bounded selection cases including empty, partial, ties and long input\n";
}
