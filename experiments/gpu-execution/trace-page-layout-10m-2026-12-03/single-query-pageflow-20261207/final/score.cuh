#pragma once
// path 0: FP16 inputs / FP32 FMA; 1: register MMA FP16 / FP32;
// path 2: native half2 FMA, at most four terms per component, FP32 reduction.
__device__ __forceinline__ unsigned pair_load(const half* p,int j){
 return j<200?*reinterpret_cast<const unsigned*>(p+j):0u;
}
__device__ __forceinline__ unsigned vector_pair(const unsigned*cache,const int*cs,const int*enabled,int row,int j){
 if(row>=16 || !enabled[row] || j>=200)return 0u;
 return pair_load(reinterpret_cast<const half*>(cache+(size_t)cs[row/3]*1024)+(row%3)*528,j);
}
__device__ __forceinline__ bool candidate_group_live(const int*enabled,int warp){
 int active=0;for(int i=0;i<6;i++)active|=enabled[warp*6+i];return active!=0;
}
template<int W,bool CAND>
__device__ __forceinline__ void mma_rows(const unsigned*cache,const int*cs,const int*enabled,const half*q,float*values,float*partial,int tid){
  constexpr int used=CAND?2:W;
  int lane=tid&31,warp=tid>>5;int row=lane>>2,t=lane&3;float c0=0,c1=0,c2=0,c3=0;
  if(warp<used && (!CAND || candidate_group_live(enabled,warp))){
   int ra=CAND?(row<6?warp*6+row:16):row;
   int rb=CAND?16:row+8;
   constexpr int shift=W==2?1:(W==4?2:0);
   int begin=((13*warp+W-1)>>shift)*16,end=((13*(warp+1)+W-1)>>shift)*16;
   if(CAND){begin=0;end=208;}
   #pragma unroll 1
   for(int k=begin;k<end;k+=16){
    unsigned a0=vector_pair(cache,cs,enabled,ra,k+t*2);
    unsigned a1=vector_pair(cache,cs,enabled,rb,k+t*2);
    unsigned a2=vector_pair(cache,cs,enabled,ra,k+t*2+8);
    unsigned a3=vector_pair(cache,cs,enabled,rb,k+t*2+8);
    unsigned b0=pair_load(q,k+t*2),b1=pair_load(q,k+t*2+8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
     : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
     : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
   }
   if(t==0){
    if(CAND){if(row<6 && enabled[ra])values[ra]=c0;}
    else if(W==1){values[row]=c0;values[row+8]=c2;}
    else if(warp>0){
     if(enabled[row])partial[(warp-1)*16+row]=c0;
     if(enabled[row+8])partial[(warp-1)*16+row+8]=c2;
    }
   }
  }
  if(W>1){
   // Every CTA thread participates. Warp 0 keeps its own partial in registers.
   __syncthreads();
   if(warp==0 && t==0){
    if(enabled[row]){
#pragma unroll
     for(int w=1;w<W;w++)c0+=partial[(w-1)*16+row];values[row]=c0;}
    if(enabled[row+8]){
#pragma unroll
     for(int w=1;w<W;w++)c2+=partial[(w-1)*16+row+8];values[row+8]=c2;}
   }
  }

}
__device__ __forceinline__ void score_rows(const unsigned*cache,const int*cs,const int*enabled,const half*q,float*values,float*partial,int path,int tid){
 if(path==1){mma_rows<1,false>(cache,cs,enabled,q,values,partial,tid);return;}
 if(path==3){mma_rows<2,false>(cache,cs,enabled,q,values,partial,tid);return;}
 if(path==4){mma_rows<4,false>(cache,cs,enabled,q,values,partial,tid);return;}
 if(path==5){mma_rows<1,true>(cache,cs,enabled,q,values,partial,tid);return;}
 int lane=tid&31,warp=tid>>5;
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
