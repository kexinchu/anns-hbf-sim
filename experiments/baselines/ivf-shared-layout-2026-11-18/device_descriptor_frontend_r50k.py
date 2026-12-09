"""Original-IMI custom topR -> GPU page/64-byte-sector descriptors.
No hardware protocol/issue engine is implemented. All kernels run on producer stream.
"""
import numpy as np
import cupy as cp

CODE=r'''
__device__ unsigned scan(unsigned v,unsigned*t){unsigned lane=threadIdx.x;t[lane]=v;__syncthreads();for(int d=1;d<256;d*=2){unsigned a=lane>=d?t[lane-d]:0;__syncthreads();t[lane]+=a;__syncthreads();}return t[lane];}
extern "C" __global__ void order_positions(const int*in,int*out,const unsigned*state,int k,int full){int i=blockIdx.x*256+threadIdx.x;if(i>=k)return;int x=in[i];if(!full){out[i]=x;return;}int split=state[2],lo=i<split?split:0,hi=i<split?k:split,begin=lo;while(lo<hi){int m=(lo+hi)/2;if(in[m]<x)lo=m+1;else hi=m;}int own=i<split?i:i-split;out[own+lo-begin]=x;}
extern "C" __global__ void expand(const int*pos,int k,const unsigned*meta,const int*ends,const unsigned*rawbase,unsigned long long*pages,unsigned long long*masks,unsigned*state,int*recordpos,unsigned char*byteoffset){int i=blockIdx.x*256+threadIdx.x;if(i>=k)return;int x=pos[i];recordpos[i]=x;if(x<0||x>=ends[316]){atomicExch(state+2,1u);pages[2*i]=pages[2*i+1]=0;masks[2*i]=masks[2*i+1]=0;return;}int lo=0,hi=317;while(lo<hi){int m=(lo+hi)/2;if(ends[m]<=x)lo=m+1;else hi=m;}int r=lo;unsigned long long address=((unsigned long long)meta[r*4+2]<<50)+(unsigned long long)rawbase[r]*4096+(unsigned long long)(x-meta[r*4+3])*132;byteoffset[i]=address&63;unsigned long long first=address>>12,last=(address+131)>>12,a=0,b=0;for(unsigned long long sector=address>>6;sector<=((address+131)>>6);sector++){unsigned long long bit=1ull<<(sector&63);if((sector>>6)==first)a|=bit;else b|=bit;}pages[2*i]=first;pages[2*i+1]=last;masks[2*i]=a;masks[2*i+1]=b;}
extern "C" __global__ void page_flags(const unsigned long long*pages,int n,unsigned*rank,unsigned*blocks){__shared__ unsigned tmp[256];int i=blockIdx.x*256+threadIdx.x;unsigned flag=i<n&&(i==0||pages[i]!=pages[i-1]);unsigned value=scan(flag,tmp);if(i<n)rank[i]=value;if(threadIdx.x==255)blocks[blockIdx.x]=value;}
extern "C" __global__ void block_prefix(unsigned*blocks,int n,unsigned*total){__shared__ unsigned tmp[512];int t=threadIdx.x;unsigned v=t<n?blocks[t]:0;tmp[t]=v;__syncthreads();for(int d=1;d<512;d*=2){unsigned a=t>=d?tmp[t-d]:0;__syncthreads();tmp[t]+=a;__syncthreads();}unsigned s=tmp[t];if(t<n)blocks[t]=s-v;if(t==511)*total=s;}
extern "C" __global__ void compact_pages(const unsigned long long*pages,const unsigned long long*masks,int n,const unsigned*rank,const unsigned*blocks,unsigned long long*outpages,unsigned long long*outmasks,unsigned*groups){int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;unsigned group=blocks[blockIdx.x]+rank[i]-1;groups[i]=group;if(i==0||pages[i]!=pages[i-1])outpages[group]=pages[i];atomicOr(outmasks+group,masks[i]);}
extern "C" __global__ void sector_counts(const unsigned long long*masks,const unsigned*state,int capacity,unsigned*rank,unsigned*blocks){__shared__ unsigned tmp[256];int i=blockIdx.x*256+threadIdx.x;unsigned v=i<capacity&&i<state[0]?__popcll(masks[i]):0;unsigned value=scan(v,tmp);if(i<capacity)rank[i]=value;if(threadIdx.x==255)blocks[blockIdx.x]=value;}
extern "C" __global__ void emit_sectors(const unsigned long long*pages,const unsigned long long*masks,const unsigned*state,const unsigned*rank,const unsigned*blocks,unsigned*offsets,unsigned long long*addresses){int i=blockIdx.x*256+threadIdx.x;if(i>=state[0])return;unsigned long long mask=masks[i];unsigned count=__popcll(mask),base=blocks[blockIdx.x]+rank[i]-count;offsets[i]=base;if(i+1==state[0])offsets[i+1]=base+count;unsigned j=0;while(mask){int sector=__ffsll(mask)-1;addresses[base+j++]=(pages[i]<<12)|((unsigned long long)sector<<6);mask&=mask-1;}}
extern "C" __global__ void assembly(int k,const unsigned*state,const unsigned*groups,const unsigned long long*expanded_masks,const unsigned long long*masks,const unsigned*offsets,unsigned*references){int i=blockIdx.x*256+threadIdx.x;if(i>=k||state[2])return;int first=__ffsll(expanded_masks[2*i])-1;for(int j=0;j<3;j++){int sector=first+j;unsigned group=groups[2*i+(sector>=64)];sector&=63;unsigned long long before=sector?(1ull<<sector)-1:0;references[3*i+j]=offsets[group]+__popcll(masks[group]&before);}}
'''
NAMES=('order_positions','expand','page_flags','block_prefix','compact_pages','sector_counts','emit_sectors','assembly')
KERNELS={name:cp.RawKernel(CODE,name) for name in NAMES}
def precompile_frontend():
 for kernel in KERNELS.values():kernel.compile()
 x=cp.empty(1,'u8');x.fill(0);cp.cuda.Device().synchronize();del x
 cp.get_default_memory_pool().free_all_blocks()

class DescriptorFrontend:
 def __init__(self,producer,k,raw_page_offsets):
  assert 0<k<=50000 and (2*k+255)//256<=512
  self.p=producer;self.k=k;self.n=2*k;self.nb=(self.n+255)//256
  self.raw_page_offsets=raw_page_offsets
  assert np.all(raw_page_offsets>=0) and int(raw_page_offsets.max())<2**32
  # These outputs must be allocated BEFORE sizing the producer arena.
  self.storage=cp.empty(81*k+1296,'u1');offset=0
  def output(count,dtype):
   nonlocal offset
   size=np.dtype(dtype).itemsize;offset=(offset+size-1)//size*size
   result=self.storage[offset:offset+count*size].view(dtype);assert result.size==count
   offset+=count*size;return result
  self.pages=output(2*k,'u8');self.masks=output(2*k,'u8')
  self.sector_addresses=output(3*k,'u8');self.sector_offsets=output(2*k+1,'u4')
  self.counts=output(3,'u4') # page count, sector count, invalid-position flag
  self.record_positions=output(k,'i4');self.record_sector_indices=output(3*k,'u4').reshape(k,3);self.record_byte_offsets=output(k,'u1')
  self.rawbase=output(317,'u4');self.pin=cp.cuda.alloc_pinned_memory(317*4)
  self.hostbase=np.frombuffer(self.pin,'u4',count=317)
  self.persistent_bytes=self.storage.nbytes;assert offset<=self.persistent_bytes
  producer.snap('frontend_persistent_outputs_before_arena')
 def attach(self,serving):
  assert serving.method=='custom' and serving.k==self.k
  self.serving=serving;arena=serving.w.candidates.view('u1');offset=0
  def view(count,dtype):
   nonlocal offset
   size=np.dtype(dtype).itemsize;offset=(offset+size-1)//size*size
   out=arena[offset:offset+count*size].view(dtype);assert out.size==count
   offset+=count*size;return out
  self.ordered=view(self.k,'i4');self.expanded_pages=view(self.n,'u8');self.expanded_masks=view(self.n,'u8')
  self.rank=view(self.n,'u4');self.groups=view(self.n,'u4');self.blocks=view(self.nb,'u4')
  self.scratch_bytes=offset;assert offset<=arena.nbytes
  assert self.scratch_bytes==52*self.k+4*self.nb+4*(self.k%2)
  self.arena_owner=arena
 def prepare(self,cells):
  # CPU route metadata only, never selected IDs; include in common entrypoint wall.
  assert len(cells)==317
  self.hostbase[:]=self.raw_page_offsets[cells]
 def run(self):
  p=self.p;k=self.k;s=self.serving
  with p.stream:
   cp.cuda.runtime.memcpyAsync(self.rawbase.data.ptr,self.hostbase.ctypes.data,self.hostbase.nbytes,cp.cuda.runtime.memcpyHostToDevice,p.stream.ptr)
   self.counts.fill(0);self.masks.fill(0)
   KERNELS['order_positions'](((k+255)//256,),(256,),(s.output,self.ordered,s.w.radix.state,np.int32(k),np.int32(s.last_kind=='full')))
   KERNELS['expand'](((k+255)//256,),(256,),(self.ordered,np.int32(k),p.meta,p.ends,self.rawbase,self.expanded_pages,self.expanded_masks,self.counts,self.record_positions,self.record_byte_offsets))
   KERNELS['page_flags']((self.nb,),(256,),(self.expanded_pages,np.int32(self.n),self.rank,self.blocks))
   KERNELS['block_prefix']((1,),(512,),(self.blocks,np.int32(self.nb),self.counts))
   KERNELS['compact_pages']((self.nb,),(256,),(self.expanded_pages,self.expanded_masks,np.int32(self.n),self.rank,self.blocks,self.pages,self.masks,self.groups))
   KERNELS['sector_counts']((self.nb,),(256,),(self.masks,self.counts,np.int32(self.n),self.rank,self.blocks))
   KERNELS['block_prefix']((1,),(512,),(self.blocks,np.int32(self.nb),self.counts[1:2]))
   KERNELS['emit_sectors']((self.nb,),(256,),(self.pages,self.masks,self.counts,self.rank,self.blocks,self.sector_offsets,self.sector_addresses))
   KERNELS['assembly'](((k+255)//256,),(256,),(np.int32(k),self.counts,self.groups,self.expanded_masks,self.masks,self.sector_offsets,self.record_sector_indices))
 def ledger(self):
  return dict(persistent_device_bytes=self.persistent_bytes,pinned_host_bytes=self.hostbase.nbytes,aliased_dead_score_scratch_bytes=self.scratch_bytes,selected_positions_protected=True,max_page_descriptors=2*self.k,max_sector_descriptors=3*self.k,namespace='raw byte key=(file_id<<50)+file_byte_offset; pagekey=bytekey>>12; NOT hardware wire mapping',scope='originalIMI or code/raw co-reordered within disjoint page-aligned cells; no arbitrary cross-cell map')
