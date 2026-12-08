#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <cuvs/selection/select_k.hpp>
#include <cstdio>
__global__ void threshold_c(const float*v,float*t){__shared__ float a[256];int r=blockIdx.x,j=threadIdx.x;float s=0;for(int i=j;i<20000;i+=256)s=fmaxf(s,v[r*20000+i]);a[j]=s;__syncthreads();for(int d=128;d;d/=2){if(j<d)a[j]=fmaxf(a[j],a[j+d]);__syncthreads();}if(!j)t[r]=a[0];}
__global__ void fill_c(float*x,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)x[i]=__int_as_float(0x7f800000);}
__global__ void init_c(int*x,int*off,int b){int i=threadIdx.x;if(i<=b)off[i]=i*65536;}
__global__ void end_c(const int*cnt,int*off,int b){int i=threadIdx.x;if(i<b)off[i]=i*65536+min(cnt[i],65536);}
__global__ void collect_c(const float*x,const float*t,int*cnt,int*ties,int n){int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;if(i<n&&x[(long long)r*n+i]==t[r]){int z=atomicAdd(cnt+r,1);if(z<65536)ties[r*65536+z]=i;}}
__global__ void replace_c(const float*v,const float*t,const int*ties,int*cnt,int*ids){int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;if(i<20000&&v[r*20000+i]==t[r])ids[r*20000+i]=ties[r*65536+atomicAdd(cnt+r,1)];}
struct Custom {raft::device_resources res;unsigned*m;int*ends,*prefix,*cnt,*ties,*sorted,*offset,*next,*endoff;float*table,*threshold;void*temp;size_t bytes;cudaEvent_t e[5];};
extern "C" void* custom_create(void*stream){auto*p=new Custom;raft::resource::set_cuda_stream(p->res,rmm::cuda_stream_view((cudaStream_t)stream));cudaMalloc(&p->m,64*317*16);cudaMalloc(&p->ends,64*317*4);cudaMalloc(&p->prefix,64*317*4);cudaMalloc(&p->table,64ULL*317*2048*4);cudaMalloc(&p->threshold,64*4);cudaMalloc(&p->cnt,64*4);cudaMalloc(&p->next,64*4);cudaMalloc(&p->ties,64*65536*4);cudaMalloc(&p->sorted,64*65536*4);cudaMalloc(&p->offset,65*4);cudaMalloc(&p->endoff,64*4);p->bytes=0;cub::DeviceSegmentedRadixSort::SortKeys(nullptr,p->bytes,p->ties,p->sorted,64*65536,64,p->offset,p->endoff);cudaMalloc(&p->temp,p->bytes);for(auto&e:p->e)cudaEventCreate(&e);return p;}
extern "C" int custom_run(void*h,const unsigned long long*c0,const unsigned long long*c1,const unsigned*cells,const unsigned*gm,const float*q,const float*coarse,const float*book,float*scores,float*v,int*ids,int b,int n,int nb,float*ms,int*counts){try{auto&p=*(Custom*)h;auto st=raft::resource::get_cuda_stream(p.res);cudaEventRecord(p.e[0],st);
 build<<<dim3(1,b),512,0,st>>>(cells,gm,p.m,p.ends,p.prefix,4096);lut<<<dim3((317*2048+255)/256,b),256,0,st>>>(cells,q,coarse,book,p.table,256);cudaEventRecord(p.e[1],st);
 fill_c<<<(b*n+255)/256,256,0,st>>>(scores,b*n);shared_scan<<<dim3(nb,b),256,0,st>>>(c0,c1,p.m,p.prefix,p.table,scores,n,4096);cudaEventRecord(p.e[2],st);
 cuvs::selection::select_k(p.res,raft::make_device_matrix_view<const float,int64_t>(scores,b,n),std::nullopt,raft::make_device_matrix_view<float,int64_t>(v,b,20000),raft::make_device_matrix_view<int,int64_t>(ids,b,20000),true,false);cudaEventRecord(p.e[3],st);
 threshold_c<<<b,256,0,st>>>(v,p.threshold);init_c<<<1,256,0,st>>>(p.ties,p.offset,b);cudaMemsetAsync(p.cnt,0,b*4,st);cudaMemsetAsync(p.next,0,b*4,st);collect_c<<<dim3((n+255)/256,b),256,0,st>>>(scores,p.threshold,p.cnt,p.ties,n);end_c<<<1,256,0,st>>>(p.cnt,p.endoff,b);cub::DeviceSegmentedRadixSort::SortKeys(p.temp,p.bytes,p.ties,p.sorted,b*65536,b,p.offset,p.endoff,0,32,st);replace_c<<<dim3((20000+255)/256,b),256,0,st>>>(v,p.threshold,p.sorted,p.next,ids);cudaEventRecord(p.e[4],st);cudaMemcpyAsync(counts,p.cnt,b*4,cudaMemcpyDeviceToHost,st);cudaStreamSynchronize(st);for(int i=0;i<4;i++)cudaEventElapsedTime(ms+i,p.e[i],p.e[i+1]);return int(cudaGetLastError());}catch(std::exception const&e){fprintf(stderr,"custom: %s\n",e.what());return -1;}}
