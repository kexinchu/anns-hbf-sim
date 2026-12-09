"""Functional sector-payload fixture consumer, not HBF ingress or an issuer.
Exact uint8 squared L2, original-ID tie; all operations use producer stream.
"""
import numpy as np
import cupy as cp
CODE=r'''
__device__ unsigned char record_byte(const unsigned char*payload,const unsigned*refs,unsigned offset,int d){unsigned x=offset+d;return payload[(unsigned long long)refs[x/64]*64+(x%64)];}
extern "C" __global__ void exact_keys(const unsigned char*payload,const unsigned*refs,const unsigned char*offsets,const float*q,int k,const unsigned*counts,unsigned long long*keys,unsigned*error){int i=blockIdx.x*256+threadIdx.x;if(i>=k)return;unsigned nsectors=counts[1];const unsigned*r=refs+3*i;unsigned off=offsets[i];if(counts[2]||nsectors>3*k||off>60||(off&3)||r[0]>=nsectors||r[1]>=nsectors||r[2]>=nsectors){atomicExch(error,1u);keys[i]=~0ull;return;}unsigned id=0;for(int b=0;b<4;b++)id|=(unsigned)record_byte(payload,r,off,b)<<(8*b);if(id>=1000000000u){atomicExch(error,2u);keys[i]=~0ull;return;}unsigned distance=0;for(int d=0;d<128;d++){int delta=(int)record_byte(payload,r,off,d+4)-(int)q[d];distance+=delta*delta;}keys[i]=((unsigned long long)distance<<32)|id;}
extern "C" __global__ void exact_top10(const unsigned long long*keys,int k,unsigned long long*out){__shared__ unsigned long long scratch[256];__shared__ unsigned long long previous;int lane=threadIdx.x;if(lane==0)previous=0;__syncthreads();for(int rank=0;rank<10;rank++){unsigned long long best=~0ull;for(int i=lane;i<k;i+=256){unsigned long long key=keys[i];if((rank==0||key>previous)&&key<best)best=key;}scratch[lane]=best;__syncthreads();for(int stride=128;stride;stride>>=1){if(lane<stride&&scratch[lane+stride]<scratch[lane])scratch[lane]=scratch[lane+stride];__syncthreads();}if(lane==0){previous=scratch[0];out[rank]=previous;}__syncthreads();}}
'''
EXACT=cp.RawKernel(CODE,'exact_keys');TOP10=cp.RawKernel(CODE,'exact_top10')
def precompile_consumer():
 EXACT.compile();TOP10.compile()

class SectorRawConsumer:
 def __init__(self,producer,k):
  assert 10<=k<=20000 and producer.max_r==k
  self.p=producer;self.k=k
  # Replace, do not alias or simultaneously retain, the old compact132R buffer.
  producer.stream.synchronize();del producer.raw_records
  cp.get_default_memory_pool().free_all_blocks()
  producer.raw_records=cp.empty((3*k,64),'u1')
  self.payload=producer.raw_records
  self.keys=producer.raw_distances.view('u8')
  self.storage=cp.empty(96,'u1');self.top10=self.storage[:80].view('u8');self.error=self.storage[80:84].view('u4')
  producer.snap('sector_payload192R_replaces_compact132R_before_arena')
 def run(self,frontend):
  assert frontend.k==self.k
  # CPU fixture supplies exactly the device descriptor order before this call.
  # Device count never needs to be exported in a future real receiver.
  with self.p.stream:
   self.error.fill(0)
   # Count remains on device; no host scalar or hidden synchronization.
   EXACT(((self.k+255)//256,),(256,),(self.payload,frontend.record_sector_indices,frontend.record_byte_offsets,self.p.q,np.int32(self.k),frontend.counts,self.keys,self.error))
   TOP10((1,),(256,),(self.keys,np.int32(self.k),self.top10))
 def ledger(self):
  return dict(sector_payload_bytes=self.payload.nbytes,compound_key_bytes=self.keys.nbytes,retained_index_bytes=self.p.raw_indices.nbytes,consumer_output_bytes=self.storage.nbytes,actual_raw_staging_bytes=self.payload.nbytes+self.keys.nbytes+self.p.raw_indices.nbytes,additional_payload_vs_compact_bytes=60*self.k,compact_buffer_replaced=True,scope='Preloaded sector fixture only; no HBF receiver, AXI issuer, asynchronous arrival or end-to-end timing')

