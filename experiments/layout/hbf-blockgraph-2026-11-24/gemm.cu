#include <cuda_runtime.h>
#include <cublas_v2.h>
static cublasHandle_t h;
extern "C" int init(){return cublasCreate(&h);}
extern "C" int gemm(const void*x,const void*q,float*out,int n,void*stream){cublasSetStream(h,(cudaStream_t)stream);float a=1,b=0;return cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,64,1,208,&a,x,CUDA_R_16BF,208,64*208,q,CUDA_R_16BF,208,208,&b,out,CUDA_R_32F,64,64,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);}
extern "C" int gemm_m(const void*x,const void*q,float*out,int n,int m,void*stream){cublasSetStream(h,(cudaStream_t)stream);float a=1,b=0;return cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,64,m,208,&a,x,CUDA_R_16BF,208,64*208,q,CUDA_R_16BF,208,m*208,&b,out,CUDA_R_32F,64,64*m,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);}
