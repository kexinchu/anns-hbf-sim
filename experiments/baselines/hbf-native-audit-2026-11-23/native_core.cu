#include "ivf_pq/ivf_pq_compute_similarity.cuh"
#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <cstdio>
extern "C" int prod_lex(void*,const unsigned long long*,unsigned long long*,int*,int,int,int,int);
namespace pq=cuvs::neighbors::ivf_pq;
__global__ void thresholds(const float*v,float*t){__shared__ float s[256];int q=blockIdx.x,j=threadIdx.x;float x=0;for(int i=j;i<20000;i+=256)x=fmaxf(x,v[q*20000+i]);s[j]=x;__syncthreads();for(int d=128;d;d/=2){if(j<d)s[j]=fmaxf(s[j],s[j+d]);__syncthreads();}if(!j)t[q]=s[0];}
__global__ void canonical(const float*center,const float*book,const unsigned char*const*data,const unsigned*cells,const unsigned*ends,const float*q,const float*threshold,const float*scores,unsigned long long*keys,int n){int i=blockIdx.x*256+threadIdx.x,qi=blockIdx.y;if(i>=n)return;float s=scores[(long long)qi*n+i];if(i<ends[qi*317+316]&&fabsf(s-threshold[qi])<=1.f+1.e-4f*fabsf(threshold[qi])){int lo=0,hi=317;while(lo<hi){int m=(lo+hi)/2;if(ends[qi*317+m]<=i)lo=m+1;else hi=m;}unsigned c=cells[qi*317+lo];int local=i-(lo?ends[qi*317+lo-1]:0);auto*code=data[c]+(long long)local*16;s=0;for(int sub=0;sub<8;sub++){float ss=0;for(int j=0;j<16;j++){int dim=sub*16+j;float res=__fsub_rn(q[qi*128+dim],center[(long long)c*128+dim]);float d=__fsub_rn(book[(sub*16+j)*256+code[sub]],res);ss=__fadd_rn(ss,__fmul_rn(d,d));}s=__fadd_rn(s,ss);}}keys[(long long)qi*n+i]=((unsigned long long)__float_as_uint(s)<<32)|(unsigned)i;}
struct Plan {raft::device_resources res; pq::detail::selected<float,float> kernel; float*lut,*threshold;unsigned long long*keys,*selected; cudaEvent_t e[4]; unsigned b,n;};
extern "C" void* make_plan(int b,int n,void*stream){try{
 auto*p=new Plan;p->b=b;p->n=n;raft::resource::set_cuda_stream(p->res,rmm::cuda_stream_view((cudaStream_t)stream));
 cudaDeviceProp prop;int dev;cudaGetDevice(&dev);cudaGetDeviceProperties(&prop,dev);
 p->kernel=pq::detail::compute_similarity_select<float,float>(prop,false,1,1.0,8,8,128,b,317,20000);
 cudaMalloc(&p->lut,p->kernel.device_lut_size*sizeof(float));cudaMalloc(&p->threshold,b*4);cudaMalloc(&p->keys,(size_t)b*n*8);cudaMalloc(&p->selected,(size_t)b*20000*8);for(auto&e:p->e)cudaEventCreate(&e);return p;
 }catch(std::exception const&e){fprintf(stderr,"native create: %s\n",e.what());return nullptr;}}
extern "C" size_t plan_lut_bytes(void*h){return ((Plan*)h)->kernel.device_lut_size*sizeof(float);}
extern "C" int run_plan(void*h,const float*centers,const float*book,const unsigned char*const*data,const unsigned*cells,const unsigned*ends,const float*q,float*scores,float*vals,int*ids,float*timing,int select){try{
 auto&p=*(Plan*)h;auto st=raft::resource::get_cuda_stream(p.res);cuvs::neighbors::filtering::ivf_to_sample_filter<int64_t,cuvs::neighbors::filtering::none_sample_filter> filter{nullptr,{}};
 cudaEventRecord(p.e[0],st);
 pq::detail::compute_similarity_run<float,float>(p.kernel,st,128,317,8,p.b,0,cuvs::distance::DistanceType::L2Expanded,pq::codebook_gen::PER_SUBSPACE,20000,p.n,centers,book,data,cells,ends,q,nullptr,nullptr,filter,p.lut,scores,nullptr);
 cudaEventRecord(p.e[1],st);
 if(select)cuvs::selection::select_k(p.res,raft::make_device_matrix_view<const float,int64_t>(scores,p.b,p.n),std::nullopt,raft::make_device_matrix_view<float,int64_t>(vals,p.b,20000),raft::make_device_matrix_view<int,int64_t>(ids,p.b,20000),true,false);
 cudaEventRecord(p.e[2],st);
 if(select==2){thresholds<<<p.b,256,0,st>>>(vals,p.threshold);canonical<<<dim3((p.n+255)/256,p.b),256,0,st>>>(centers,book,data,cells,ends,q,p.threshold,scores,p.keys,p.n);if(prod_lex(&p.res,p.keys,p.selected,ids,p.b,p.n,20000,3))return -2;}
 cudaEventRecord(p.e[3],st);cudaEventSynchronize(p.e[3]);for(int i=0;i<3;i++)cudaEventElapsedTime(timing+i,p.e[i],p.e[i+1]);return int(cudaGetLastError());
 }catch(std::exception const&e){fprintf(stderr,"native run: %s\n",e.what());return -1;}}
extern "C" void free_plan(void*h){auto*p=(Plan*)h;cudaFree(p->lut);cudaFree(p->threshold);cudaFree(p->keys);cudaFree(p->selected);for(auto&e:p->e)cudaEventDestroy(e);delete p;}
