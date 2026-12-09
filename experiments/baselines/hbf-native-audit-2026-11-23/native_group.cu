#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdio>
#include <algorithm>
using U=unsigned;using K=unsigned long long;
struct Valid {__device__ bool operator()(K x)const{return x!=~K(0);}};
struct Unique {const K*x;__device__ bool operator()(int i)const{return i==0||(x[i]>>32)!=(x[i-1]>>32);}};
struct KeyAt {const K*x;__device__ K operator()(int i)const{return x[i];}};
__global__ void generate(const int*pos,const U*cells,const int*ends,const K*offset,const int*map,K*a,K*b,int n,K pages0){int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;int q=i/20000,p=pos[i],lo=0,hi=317;while(lo<hi){int m=(lo+hi)/2;if(ends[q*317+m]<=p)lo=m+1;else hi=m;}U cell=cells[q*317+lo];K addr=offset[cell]*4096+K(p-(lo?ends[q*317+lo-1]:0))*132+(cell%2?pages0*4096:0),page=addr>>12;a[i]=(page<<32)|U(i)|(map[page]<0?(1ULL<<63):0);page=(addr+131)>>12;b[i]=((addr&4095)+132>4096)?((page<<32)|U(i)|(map[page]<0?(1ULL<<63):0)):~K(0);}
__global__ void count_hits(const K*u,const int*num,int*nh){if(threadIdx.x||blockIdx.x)return;int lo=0,hi=*num;while(lo<hi){int m=(lo+hi)/2;if(u[m]>>63)hi=m;else lo=m+1;}*nh=lo;}
__global__ void mark(const K*u,const int*num,unsigned char*req,int maxn){int i=blockIdx.x*256+threadIdx.x;if(i<*num&&i<maxn)req[(u[i]>>32)&0x7fffffff]=1;}
__global__ void flags(const U*lru,const U*cachekeys,const unsigned char*req,unsigned char*f,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)f[i]=!req[cachekeys[lru[i]]];}
__global__ void hits(const K*u,const int*nh,const int*map,U*out,int cap){int i=blockIdx.x*256+threadIdx.x;if(i<*nh)out[cap-*nh+i]=map[(u[i]>>32)&0x7fffffff];}
struct G{int n,total,cap;K*a,*b,*unique;int*counts;unsigned char*req,*flags;U*lru;void*temp;size_t bytes;cudaEvent_t e[4];};
extern "C" void* group_create(int n,int total,int cap){auto*g=new G;g->n=n;g->total=total;g->cap=cap;cudaMalloc(&g->a,size_t(n)*16);cudaMalloc(&g->b,size_t(n)*16);cudaMalloc(&g->unique,size_t(std::min(2*n,total))*8);cudaMalloc(&g->counts,16);cudaMalloc(&g->req,total);cudaMalloc(&g->flags,cap);cudaMalloc(&g->lru,size_t(cap)*4);g->bytes=0;size_t z=0;
 cub::DeviceRadixSort::SortKeys(nullptr,z,g->a,g->b,2*n);g->bytes=std::max(g->bytes,z);
 cub::DeviceSelect::If(nullptr,z,g->b,g->a,g->counts,n,Valid{});g->bytes=std::max(g->bytes,z);
 auto ix=thrust::make_counting_iterator(0);auto flag=thrust::make_transform_iterator(ix,Unique{g->b});cub::DeviceSelect::Flagged(nullptr,z,g->b,flag,g->unique,g->counts,2*n);g->bytes=std::max(g->bytes,z);
 cub::DeviceSelect::Flagged(nullptr,z,g->lru,g->flags,g->lru,g->counts,cap);g->bytes=std::max(g->bytes,z);cudaMalloc(&g->temp,g->bytes);for(auto&e:g->e)cudaEventCreate(&e);if(cudaGetLastError()!=cudaSuccess)return nullptr;return g;}
extern "C" int group_run(void*h,const int*pos,const U*cells,const int*ends,const K*offset,const int*map,const U*cachekeys,const U*lru,K pages0,void*stream,int*counts,float*ms){auto&g=*(G*)h;auto st=(cudaStream_t)stream;cudaEventRecord(g.e[0],st);generate<<<(g.n+255)/256,256,0,st>>>(pos,cells,ends,offset,map,g.a,g.b,g.n,pages0);cub::DeviceSelect::If(g.temp,g.bytes,g.b,g.a+g.n,g.counts,g.n,Valid{},st);int cross;cudaMemcpyAsync(&cross,g.counts,4,cudaMemcpyDeviceToHost,st);cudaStreamSynchronize(st);int nf=g.n+cross;cudaEventRecord(g.e[1],st);
 cub::DeviceRadixSort::SortKeys(g.temp,g.bytes,g.a,g.b,nf,0,64,st);auto ix=thrust::make_counting_iterator(0);auto flag=thrust::make_transform_iterator(ix,Unique{g.b});cub::DeviceSelect::Flagged(g.temp,g.bytes,g.b,flag,g.unique,g.counts+1,nf,st);count_hits<<<1,1,0,st>>>(g.unique,g.counts+1,g.counts+2);cudaEventRecord(g.e[2],st);
 cudaMemsetAsync(g.req,0,g.total,st);mark<<<(std::min(nf,g.total)+255)/256,256,0,st>>>(g.unique,g.counts+1,g.req,std::min(nf,g.total));flags<<<(g.cap+255)/256,256,0,st>>>(lru,cachekeys,g.req,g.flags,g.cap);cub::DeviceSelect::Flagged(g.temp,g.bytes,lru,g.flags,g.lru,g.counts+3,g.cap,st);hits<<<(g.cap+255)/256,256,0,st>>>(g.unique,g.counts+2,map,g.lru,g.cap);cudaEventRecord(g.e[3],st);cudaMemcpyAsync(counts,g.counts,16,cudaMemcpyDeviceToHost,st);cudaStreamSynchronize(st);for(int i=0;i<3;i++)cudaEventElapsedTime(ms+i,g.e[i],g.e[i+1]);return int(cudaGetLastError());}
extern "C" void group_ptrs(void*h,void**out){auto&g=*(G*)h;out[0]=g.b;out[1]=g.unique;out[2]=g.lru;}
extern "C" void group_free(void*h){auto*g=(G*)h;cudaFree(g->a);cudaFree(g->b);cudaFree(g->unique);cudaFree(g->counts);cudaFree(g->req);cudaFree(g->flags);cudaFree(g->lru);cudaFree(g->temp);for(auto&e:g->e)cudaEventDestroy(e);delete g;}
