#include <cuda_fp16.h>
typedef unsigned long long U64;
template<class T> __device__ void convert_small(const unsigned char*x,const unsigned char*q,T*fx,T*fq,unsigned*nx,unsigned*nq,int R){
 int i=blockIdx.x*8+threadIdx.x/32,r=blockIdx.y,l=threadIdx.x%32;
 if(i<R){unsigned n=0,qn=0;for(int j=l;j<128;j+=32){unsigned a=x[((U64)r*R+i)*128+j];fx[((U64)r*R+i)*128+j]=T(float(a));n+=a*a;if(i==0){unsigned b=q[r*128+j];fq[r*16*128+j]=T(float(b));qn+=b*b;for(int col=1;col<16;col++)fq[(r*16+col)*128+j]=T(0.f);}}
 for(int k=16;k;k/=2){n+=__shfl_down_sync(0xffffffff,n,k);qn+=__shfl_down_sync(0xffffffff,qn,k);}if(l==0){nx[(U64)r*R+i]=n;if(i==0)nq[r]=qn;}}
}
extern "C" __global__ void convert_small_f16(const unsigned char*x,const unsigned char*q,__half*fx,__half*fq,unsigned*nx,unsigned*nq,int R){convert_small(x,q,fx,fq,nx,nq,R);}
extern "C" __global__ void convert_small_f32(const unsigned char*x,const unsigned char*q,float*fx,float*fq,unsigned*nx,unsigned*nq,int R){convert_small(x,q,fx,fq,nx,nq,R);}
