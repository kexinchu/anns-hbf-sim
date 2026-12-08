#pragma once
// Exact keys preserve FP32 score ordering and the original ID tie-break.
// Buffering an entire wave is legal because no graph expansion consumes an
// intermediate frontier. TopK(TopK(A) union B) == TopK(A union B).
__global__ void score_wave(Dev a,K*buffer,const int*offset){
 int t=blockIdx.x*blockDim.x+threadIdx.x,v=t/32,l=t%32;
 if(*offset==0 && t<a.s->beam)buffer[t]=a.front[t];
 if(v>=a.s->npage*3)return;
 U p=a.pages[v/3];int r=v%3;K result=0;
 if(p*3+r<N){U id=a.order[p*3+r];const float*x=(const float*)(a.cache+(size_t)(a.s->ncache+v/3)*4096+r*1056);float val=0;
  for(int d=l;d<200;d+=32)val+=x[d]*a.queries[(size_t)a.s->qi*200+d];
  for(int o=16;o;o/=2)val+=__shfl_down_sync(0xffffffff,val,o);result=key(val,id);}
 if(!l)buffer[a.s->beam+*offset*3+v]=result;
}
__global__ void set_wave_batch(Dev a,int*offset,int n,int prior){if(!threadIdx.x){a.s->npage=n;*offset=prior;}}
__global__ void set_merge_size(int*out,int n){if(!threadIdx.x)*out=n;}
__global__ void wave_faiss(const K*in,K*out,const int*n){select_top(in,*n,out,SEARCH_BEAM);}
__global__ void fixed_faiss(const K*in,K*out,int n){select_top(in,n,out,SEARCH_BEAM);}
// Each tile retains exactly its top128; dropping lower keys cannot remove a
// global top128 key. Iterate until one tile remains. Padded zero keys are the
// same empty sentinel as the original selector.
template<int THREADS=128,int ITEMS=8>
__global__ void radix_tile_top128(const K*in,K*out,int capacity,const int*actual){
 using Sort=cub::BlockRadixSort<K,THREADS,ITEMS>;
 __shared__ typename Sort::TempStorage temp;
 K x[ITEMS];int base=blockIdx.x*(THREADS*ITEMS)+threadIdx.x*ITEMS;
 int n=actual?*actual:capacity;
 #pragma unroll
 for(int j=0;j<ITEMS;j++)x[j]=base+j<n?in[base+j]:K(0);
 Sort(temp).SortDescending(x);
 #pragma unroll
 for(int j=0;j<ITEMS;j++)if(threadIdx.x*ITEMS+j<SEARCH_BEAM)out[blockIdx.x*SEARCH_BEAM+threadIdx.x*ITEMS+j]=x[j];
}
