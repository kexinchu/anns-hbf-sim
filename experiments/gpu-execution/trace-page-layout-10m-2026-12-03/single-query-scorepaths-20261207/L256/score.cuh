#pragma once
// path 0: FP16 inputs / FP32 FMA; 1: register MMA FP16 / FP32;
// path 2: native half2 FMA, at most four terms per component, FP32 reduction.
__device__ __forceinline__ unsigned pair_load(const half* p,int j){
 return j<200?*reinterpret_cast<const unsigned*>(p+j):0u;
}
__device__ __forceinline__ unsigned vector_pair(const unsigned*cache,const int*cs,const int*enabled,int row,int j){
 if(!enabled[row] || j>=200)return 0u;
 return pair_load(reinterpret_cast<const half*>(cache+(size_t)cs[row/3]*1024)+(row%3)*528,j);
}
__device__ __forceinline__ void score_rows(const unsigned*cache,const int*cs,const int*enabled,const half*q,float*values,int path,int tid){
 int lane=tid&31,warp=tid>>5;
 if(path==1){
  if(warp==0){
   int row=lane>>2,t=lane&3;float c0=0,c1=0,c2=0,c3=0;
   #pragma unroll 1
   for(int k=0;k<208;k+=16){
    unsigned a0=vector_pair(cache,cs,enabled,row,k+t*2);
    unsigned a1=vector_pair(cache,cs,enabled,row+8,k+t*2);
    unsigned a2=vector_pair(cache,cs,enabled,row,k+t*2+8);
    unsigned a3=vector_pair(cache,cs,enabled,row+8,k+t*2+8);
    unsigned b0=pair_load(q,k+t*2),b1=pair_load(q,k+t*2+8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
     : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
     : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
   }
   if(t==0){values[row]=c0;values[row+8]=c2;}
  }
 }else{
  for(int row=warp;row<16;row+=8)if(enabled[row]){
   const half*x=reinterpret_cast<const half*>(cache+(size_t)cs[row/3]*1024)+(row%3)*528;
   float s0=0,s1=0;half2 h=__float2half2_rn(0.f);
   for(int j=lane*2;j<200;j+=64){
    half2 a=*reinterpret_cast<const half2*>(x+j),b=*reinterpret_cast<const half2*>(q+j);
    if(path==2)h=__hfma2(a,b,h);
    else{float2 af=__half22float2(a),bf=__half22float2(b);s0=fmaf(af.x,bf.x,s0);s1=fmaf(af.y,bf.y,s1);}
   }
   if(path==2){float2 z=__half22float2(h);s0=z.x;s1=z.y;}
   float sum=s0+s1;
   for(int delta=16;delta;delta>>=1)sum+=__shfl_down_sync(0xffffffff,sum,delta);
   if(lane==0)values[row]=sum;
  }
 }
}
