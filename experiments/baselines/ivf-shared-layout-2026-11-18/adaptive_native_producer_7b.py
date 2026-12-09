"""Standard full-resident PQ producer with compact metadata and exact adaptive selection.
GPU runtime only on kexin-server; no index build, no query routing policy changes.
"""
import hashlib,socket
import numpy as np,cupy as cp
from bounded_select import BoundedWorkspace
from tiled_select import TiledWorkspace
assert socket.gethostname()=='kexin-server'
BUILD=cp.RawKernel(r'''
extern "C" __global__ void build(const unsigned*cells,const unsigned*g,unsigned*m,int*ends,int*prefix){
 __shared__ int a[512],b[512];int r=threadIdx.x,n=0;if(r<317){unsigned c=cells[r];n=g[c*2];m[r*4]=n;m[r*4+1]=g[c*2+1];m[r*4+2]=c&1;}a[r]=n;b[r]=(n+255)/256;__syncthreads();
 for(int step=1;step<512;step*=2){int va=r>=step?a[r-step]:0,vb=r>=step?b[r-step]:0;__syncthreads();a[r]+=va;b[r]+=vb;__syncthreads();}if(r<317){m[r*4+3]=a[r]-n;ends[r]=a[r];prefix[r]=b[r];}}
''','build')
LUT=cp.RawKernel(r'''
extern "C" __global__ void lut(const unsigned*cells,const float*q,const float*coarse,const float*book,float*table,int ks){int i=blockIdx.x*256+threadIdx.x;if(i>=317*8*ks)return;int r=i/(8*ks),sub=i/ks%8,label=i%ks;unsigned c=cells[r];float s=0;for(int j=0;j<16;j++){int dim=sub*16+j,part=dim/64,cent=part?c%1024:c/1024;float residual=q[dim]-coarse[(part*1024+cent)*64+dim%64];float d=book[(sub*ks+label)*16+j]-residual;s+=d*d;}table[i]=s;}
''','lut',options=('--fmad=false',))
FULL=cp.RawKernel(r'''
extern "C" __global__ void full(const unsigned char*f0,const unsigned char*f1,const unsigned*m,const int*prefix,const float*table,float*out,int bits,int ks){__shared__ int r,before;if(threadIdx.x==0){int lo=0,hi=317;while(lo<hi){int mid=(lo+hi)/2;if(prefix[mid]<=blockIdx.x)lo=mid+1;else hi=mid;}r=lo;before=r?prefix[r-1]:0;}__syncthreads();int local=(blockIdx.x-before)*256+threadIdx.x;if(local>=m[r*4])return;unsigned long long pos=(unsigned long long)m[r*4+1]+local;const unsigned char*p=(m[r*4+2]?f1:f0)+pos*bits;float s=0;for(int sub=0;sub<8;sub++){int bit=sub*bits,byte=bit/8,shift=bit%8;int v=p[byte]>>shift;if(shift+bits>8)v|=p[byte+1]<<(8-shift);s+=table[(r*8+sub)*ks+(v&((1<<bits)-1))];}out[m[r*4+3]+local]=s;}
''','full')
TILE=cp.RawKernel(r'''
extern "C" __global__ void tile(const unsigned char*f0,const unsigned char*f1,const unsigned*m,const int*ends,const float*table,float*out,const int*offset,int n,int tile,int bits,int ks){int j=blockIdx.x*256+threadIdx.x;if(j>=tile)return;int i=offset[0]+j;if(i>=n){out[j]=__int_as_float(0x7f800000);return;}int lo=0,hi=317;while(lo<hi){int mid=(lo+hi)/2;if(ends[mid]<=i)lo=mid+1;else hi=mid;}int r=lo;unsigned long long pos=(unsigned long long)m[r*4+1]+i-m[r*4+3];const unsigned char*p=(m[r*4+2]?f1:f0)+pos*bits;float s=0;for(int sub=0;sub<8;sub++){int bit=sub*bits,byte=bit/8,shift=bit%8;int v=p[byte]>>shift;if(shift+bits>8)v|=p[byte+1]<<(8-shift);s+=table[(r*8+sub)*ks+(v&((1<<bits)-1))];}out[j]=s;}
''','tile')

def full_bytes(n,k):return 4*n+8*((n+255)//256)+4*k+1036
def tile_bytes(t,k):return 4*t+20*k+8*((t+k+255)//256)+1040

def precompile():
 for kernel in (BUILD,LUT,FULL,TILE):kernel.compile()
 x=cp.ones(64,'f4');w=BoundedWorkspace(64,16);w(x);t=TiledWorkspace(64,16);t.candidates.fill(1);t.offset.fill(0);t.run_step();cp.cuda.Device().synchronize()
 del x,w,t
 cp.get_default_memory_pool().free_all_blocks()

class ResidentProducer:
 def __init__(self,bits,paths,books,counts,starts,centers,max_r=20000,reserve_bytes=8*1024**2,expected_file_sha=None):
  assert bits in (4,6,7,8);precompile();self.bits=bits;self.ks=1<<bits;self.max_r=max_r;self.reserve=reserve_bytes;self.counts=counts;self.max_n=int(np.sort(counts)[-317:].sum());assert self.max_n<2**31
  assert int(counts.max())<2**32 and all(int(s[-1])<2**32 for s in starts)
  self.ledger=[];self.snap('compiled_before_corpus');self.dev=[];self.actual_file_sha={}
  for d,path in enumerate(paths):
   assert path.stat().st_size==int(starts[d][-1])*bits
   mm=np.memmap(path,'u1','r');self.dev.append(cp.asarray(mm));cp.cuda.Device().synchronize();h=hashlib.sha256(mm).hexdigest();self.actual_file_sha[path.name]=h
   if expected_file_sha is not None:assert h==expected_file_sha[path.name],'full code-file SHA mismatch'
   del mm;self.snap('loaded_file'+str(d))
  hostmeta=np.empty((len(counts),2),'u4');hostmeta[:,0]=counts
  for d in (0,1):hostmeta[d::2,1]=starts[d][:-1]
  self.gmeta=cp.asarray(hostmeta);self.coarse=cp.asarray(centers);self.book=cp.asarray(books);assert np.array_equal(cp.asnumpy(self.book),books)
  self.pin=cp.cuda.alloc_pinned_memory(317*4+128*4);self.host=np.frombuffer(self.pin,'u1',count=317*4+128*4);self.dinput=cp.empty(self.host.size,'u1');self.cells=self.dinput[:317*4].view('u4');self.q=self.dinput[317*4:].view('f4');self.meta=cp.empty((317,4),'u4');self.ends=cp.empty(317,'i4');self.prefix=cp.empty(317,'i4');self.table=cp.empty((317,8,self.ks),'f4')
  # Actual allocations for one compact final-R raw staging area and charged reserve arrays.
  # No raw ADC/top10/refinement or overlap implementation is implied.
  self.raw_records=cp.empty((max_r,132),'u1');self.raw_distances=cp.empty(max_r,'i8');self.raw_indices=cp.empty(max_r,'i4');self.stream=cp.cuda.Stream(non_blocking=True);self.snap('persistent_plus_raw_staging')
 def snap(self,label):
  free,total=cp.cuda.runtime.memGetInfo();self.ledger.append(dict(label=label,free_bytes=int(free),total_bytes=int(total),pool_used=cp.get_default_memory_pool().used_bytes(),pool_reserved=cp.get_default_memory_pool().total_bytes()))
 def prepare(self,cells,q):
  assert len(cells)==317 and len(set(map(int,cells)))==317
  self.host[:317*4].view('u4')[:]=cells;self.host[317*4:].view('f4')[:]=q;self.n=int(self.counts[cells].sum());self.nblocks=int(((self.counts[cells]+255)//256).sum());assert 0<self.n<=self.max_n
 def resize_raw_staging(self,k):
  assert 0<k<=self.max_r;cp.cuda.Device().synchronize()
  del self.raw_records,self.raw_distances,self.raw_indices;cp.get_default_memory_pool().free_all_blocks()
  self.raw_records=cp.empty((k,132),'u1');self.raw_distances=cp.empty(k,'i8');self.raw_indices=cp.empty(k,'i4')
 def setup(self):
  cp.cuda.runtime.memcpyAsync(self.dinput.data.ptr,self.host.ctypes.data,self.host.nbytes,cp.cuda.runtime.memcpyHostToDevice,cp.cuda.get_current_stream().ptr)
  BUILD((1,),(512,),(self.cells,self.gmeta,self.meta,self.ends,self.prefix));LUT(((317*8*self.ks+255)//256,),(256,),(self.cells,self.q,self.coarse,self.book,self.table,np.int32(self.ks)))
 def available(self,budget_cap=None):
  cp.cuda.Device().synchronize();cp.get_default_memory_pool().free_all_blocks();free,_=cp.cuda.runtime.memGetInfo();budget=max(0,int(free)-self.reserve);return min(budget,budget_cap) if budget_cap is not None else budget
 def plans(self,k,budget_cap=None):
  k=min(k,self.n);assert k<=self.max_r;budget=self.available(budget_cap);plans=[]
  if full_bytes(self.n,k)<=budget:plans.append(dict(kind='full',n=self.n,k=k,tile=None,bytes=full_bytes(self.n,k),budget=budget))
  # Measure the three largest legal power-of-two tiles; do not assume1M is optimal.
  t=1
  while t<k:t*=2
  while t<=max(1,self.n):
   if tile_bytes(t,k)<=budget:plans.append(dict(kind='tiled',n=self.n,k=k,tile=t,bytes=tile_bytes(t,k),budget=budget))
   t*=2
  # Keep up to three largest legal tile sizes plus full; smallest fit remains a fallback.
  full=[p for p in plans if p['kind']=='full'];tiles=[p for p in plans if p['kind']=='tiled'];return full+tiles[-3:]
 def allocate(self,plan):
  if plan['kind']=='full':return FullPlan(self,plan)
  return TilePlan(self,plan)

class FullPlan:
 def __init__(self,p,plan):
  self.p=p;self.plan=plan;self.n=plan['n'];self.k=plan['k'];self.scores=cp.empty(self.n,'f4');self.w=BoundedWorkspace(self.n,self.k);self.graphs=[]
 def adc(self):
  p=self.p;FULL((p.nblocks,),(256,),(p.dev[0],p.dev[1],p.meta,p.prefix,p.table,self.scores,np.int32(p.bits),np.int32(p.ks)))
 def select(self):return self.w(self.scores)
 def capture(self):
  with self.p.stream:
   self.p.setup();self.adc();self.select()
  self.p.stream.synchronize()
  for fn in (self.p.setup,self.adc,self.select):
   with self.p.stream:self.p.stream.begin_capture();fn();self.graphs.append(self.p.stream.end_capture())
  with self.p.stream:self.p.stream.begin_capture();self.p.setup();self.adc();self.select();self.query_graph=self.p.stream.end_capture()
 def execute(self,validate=False,reference=None,captured=True):
  p=self.p;s=p.stream;events=[cp.cuda.Event() for _ in range(4)]
  with s:
   events[0].record()
   for i,fn in enumerate((p.setup,self.adc,self.select)):
    self.graphs[i].launch(s) if captured else fn();events[i+1].record()
  events[-1].synchronize();got=cp.asnumpy(self.w.out,stream=s)
  scores=cp.asnumpy(self.scores,stream=s) if validate else None
  if validate:
   if reference is not None:assert np.array_equal(scores,reference),'full score bits mismatch'
   ref=np.lexsort((np.arange(self.n),scores))[:self.k];assert np.array_equal(np.sort(got),np.sort(ref))
  return dict(positions=np.sort(got),scores=scores,setup_ms=float(cp.cuda.get_elapsed_time(events[0],events[1])),adc_ms=float(cp.cuda.get_elapsed_time(events[1],events[2])),selection_ms=float(cp.cuda.get_elapsed_time(events[2],events[3])),total_ms=float(cp.cuda.get_elapsed_time(events[0],events[3])))

class TilePlan:
 def __init__(self,p,plan):
  self.p=p;self.plan=plan;self.n=plan['n'];self.k=plan['k'];self.t=plan['tile'];self.w=TiledWorkspace(self.t,self.k);self.graphs=[]
 def adc(self,count=None):
  count=self.t if count is None else count
  p=self.p;TILE(((count+255)//256,),(256,),(p.dev[0],p.dev[1],p.meta,p.ends,p.table,self.w.candidates[self.k:],self.w.offset,np.int32(self.n),np.int32(count),np.int32(p.bits),np.int32(p.ks)))
 def merge_count(self,count):
  self.w.n=self.k+count;self.w.radix.n=self.w.n;self.w.radix.nb=(self.w.n+255)//256
 def capture(self):
  with self.p.stream:self.p.setup();self.w.offset.fill(0);self.adc();self.w.run_step()
  self.p.stream.synchronize()
  with self.p.stream:self.p.stream.begin_capture();self.p.setup();self.graphs.append(self.p.stream.end_capture())
  for count in (self.t,(self.n-1)%self.t+1):
   self.merge_count(count)
   with self.p.stream:self.p.stream.begin_capture();self.adc(count);self.graphs.append(self.p.stream.end_capture())
   with self.p.stream:self.p.stream.begin_capture();self.w.run_step();self.graphs.append(self.p.stream.end_capture())
  with self.p.stream:
   self.p.stream.begin_capture();self.w.reset();self.p.setup()
   for offset in range(0,self.n,self.t):
    count=min(self.t,self.n-offset);self.merge_count(count);self.w.offset.fill(offset);self.adc(count);self.w.run_step()
   self.query_graph=self.p.stream.end_capture()
 def execute(self,validate=False,reference=None,captured=True):
  p=self.p;s=p.stream;host=np.empty(self.n,'f4') if validate else None;phases=[]
  begin=cp.cuda.Event();setupend=cp.cuda.Event()
  with s:
   begin.record();self.w.reset();self.graphs[0].launch(s) if captured else p.setup();setupend.record()
  setupend.synchronize();setup_ms=float(cp.cuda.get_elapsed_time(begin,setupend))
  for offset in range(0,self.n,self.t):
   size=min(self.t,self.n-offset);index=1 if size==self.t else 3;self.merge_count(size);e=[cp.cuda.Event() for _ in range(3)]
   with s:
    e[0].record();self.w.offset.fill(offset);self.graphs[index].launch(s) if captured else self.adc(size);e[1].record();self.graphs[index+1].launch(s) if captured else self.w.run_step();e[2].record()
   e[-1].synchronize();phases.append((float(cp.cuda.get_elapsed_time(e[0],e[1])),float(cp.cuda.get_elapsed_time(e[1],e[2]))))
   if validate:
    chunk=cp.asnumpy(self.w.candidates[self.k:self.k+size],stream=s);host[offset:offset+size]=chunk
    if reference is not None:assert np.array_equal(chunk,reference[offset:offset+size]),'tile score bits mismatch'
    got=cp.asnumpy(self.w.ids,stream=s);ref=np.sort(np.lexsort((np.arange(offset+size),host[:offset+size]))[:self.k]);assert np.array_equal(got,ref),'prefix exact topR mismatch'
  got=cp.asnumpy(self.w.ids,stream=s);adc=sum(x[0] for x in phases);selection=sum(x[1] for x in phases)
  return dict(positions=got,scores=host,setup_ms=setup_ms,adc_ms=adc,selection_ms=selection,total_ms=setup_ms+adc+selection,tile_phases_ms=phases,timing_scope='sum of device phase intervals; per-tile host dispatch/validation gaps excluded, not wall/E2E')
