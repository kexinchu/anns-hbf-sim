"""Standard per-block top10 union then global top10, exact unsigned64 keys.
Alternative reference only. No new ANN policy or additional persistent allocation.
"""
import numpy as np
import cupy as cp
from sector_raw_consumer_r50k import SectorRawConsumer,EXACT,TOP10,precompile_consumer

LOCAL=cp.RawKernel(r'''
extern "C" __global__ void local_top10(const unsigned long long*keys,int n,unsigned long long*out){
 __shared__ unsigned long long scratch[256];
 int lane=threadIdx.x,i=blockIdx.x*256+lane;
 unsigned long long value=i<n?keys[i]:~0ull;
 for(int rank=0;rank<10;rank++){
  scratch[lane]=value;__syncthreads();
  for(int stride=128;stride;stride>>=1){if(lane<stride&&scratch[lane+stride]<scratch[lane])scratch[lane]=scratch[lane+stride];__syncthreads();}
  unsigned long long winner=scratch[0];
  if(lane==0)out[blockIdx.x*10+rank]=winner;
  if(value==winner)value=~0ull;
  __syncthreads();
 }
}
''','local_top10')

def precompile_hierarchical():
 precompile_consumer();LOCAL.compile()

class HierarchicalSectorConsumer(SectorRawConsumer):
 def attach(self,serving):
  assert serving.method=='custom' and serving.k==self.k
  self.blocks=(self.k+255)//256;self.union_size=10*self.blocks
  arena=serving.w.candidates.view('u1');self.local_keys=arena[:8*self.union_size].view('u8')
  assert self.local_keys.size==self.union_size and self.local_keys.data.ptr%8==0
  self.alias_owner=arena
 def run(self,frontend,mode='hierarchical'):
  assert frontend.k==self.k and mode in ('single','hierarchical')
  # Invoked only after frontend completes and its expanded-page scratch is dead.
  # Persistent record references and keys are separate from this alias.
  with self.p.stream:
   self.error.fill(0)
   EXACT(((self.k+255)//256,),(256,),(self.payload,frontend.record_sector_indices,frontend.record_byte_offsets,self.p.q,np.int32(self.k),frontend.counts,self.keys,self.error))
   if mode=='single':TOP10((1,),(256,),(self.keys,np.int32(self.k),self.top10))
   else:
    LOCAL((self.blocks,),(256,),(self.keys,np.int32(self.k),self.local_keys))
    TOP10((1,),(256,),(self.local_keys,np.int32(self.union_size),self.top10))
 def ledger(self):
  info=super().ledger()
  info.update(top10_algorithms=['single_block_repeated_min','per_block_top10_then_union_top10'],hierarchical_union_keys=10*((self.k+255)//256),aliased_dead_frontend_score_scratch_bytes=80*((self.k+255)//256),extra_persistent_bytes=0,alias_lifetime='After frontend completion through consumer completion; persistent refs/candidates/keys untouched')
  return info
