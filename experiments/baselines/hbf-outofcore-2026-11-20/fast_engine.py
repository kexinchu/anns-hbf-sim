import time
import numpy as np,cupy as cp
from page_engine import Engine,P,R,CAP,TOTALPAGES,PAGES0
class FastEngine(Engine):
 def __init__(self,*args):
  super().__init__(*args)
  self.tags=cp.zeros(TOTALPAGES,'u4');self.pinned=cp.zeros(CAP,'u4');self.clock=cp.zeros(1,'u8');self.epoch=0;self.previous_pages=None
  mod=cp.RawModule(code=(P/'fast_cache.cu').read_text(),options=('--std=c++17',));self.fast={n:mod.get_function(n) for n in ['requests','allocate','release_pages','fast_gather','fast_distance','fast_fused']}
 def reset(self):
  super().reset()
  if hasattr(self,'tags'):self.tags.fill(0);self.pinned.fill(0);self.clock.fill(0);self.epoch=0;self.previous_pages=None
 def unit(self,start,B,ds,df,ids):
  if getattr(self,'active_mode','query')=='page':return Engine.unit(self,start,B,ds,df,ids)
  assert B==8
  self.epoch+=1;n=B*R;wall=time.perf_counter_ns();a=self.event();addr=cp.empty(n,'u8');pages=cp.empty(2*n,'u4');counts=cp.zeros(2,'u4')
  self.k['addresses'](((R+255)//256,B),(256,),(self.positions[start:start+B],self.cells[start:start+B],self.ends[start:start+B],self.offsets,addr,B,R,PAGES0))
  self.fast['requests'](((n+255)//256,),(256,),(addr,n,self.map,self.tags,np.uint32(self.epoch),self.pinned,pages,counts))
  self.fast['allocate'](((2*n+255)//256,),(256,),(pages,counts,self.map,self.cachekeys,self.pinned,self.clock,CAP,2*n))
  # Keep the preceding unit pinned THROUGH the next admission. This gives the
  # measured serialized replay the same victim exclusions as two-slot prefetch.
  if self.previous_pages is not None:
   old=self.previous_pages;self.fast['release_pages'](((len(old)+255)//256,),(256,),(old,self.map,self.pinned,len(old)))
  b=self.event();b.synchronize();nu,ncold=map(int,cp.asnumpy(counts));group_ms=self.ms(a,b);group_wall=(time.perf_counter_ns()-wall)/1e6
  assert nu*4096+n*132<=512*1024**2
  # Offline recorded input construction; neither routing nor cache decisions use it.
  prep=time.perf_counter_ns();pair=cp.arange(n,dtype='u8');cross=(addr&4095)+132>4096;frag=cp.concatenate((((addr>>12)<<32)|pair,(((addr[cross]>>12)+1)<<32)|pair[cross]));nf=len(frag)
  pp=(cp.asnumpy(frag)&np.uint64(0xffffffff)).astype('i8');qi=pp//R+start;rank=pp%R;raw=np.empty((nf,132),'u1');raw[:,:4]=np.asarray(self.ids[qi,rank],dtype='u4').view('u1').reshape(nf,4);raw[:,4:]=self.x[qi,rank]
  rawdev=self.buffers[0][:nf*132].view('u4');compact=self.buffers[0][:n*128].view('u4');rawdev.set(raw.reshape(-1).view('u4'));self.k['seed'](((nf+3)//4,),(128,),(rawdev,frag,addr,self.map,self.cache.view('u4'),nf));self.s.synchronize();prep_ms=(time.perf_counter_ns()-prep)/1e6
  q=self.q[start:start+B].view('u4')
  def touch():self.buffers[1][-32*1024**2:].view('u4')[:] += np.uint32(1)
  def separated():
   touch();aa=self.event();self.fast['fast_gather'](((n+3)//4,),(128,),(addr,self.map,self.cache.view('u4'),compact,ids,n));bb=self.event();self.fast['fast_distance'](((n+3)//4,),(128,),(compact,q,ds,n,R));cc=self.event();cc.synchronize();return self.ms(aa,bb),self.ms(bb,cc)
  def fused():
   touch();aa=self.event();self.fast['fast_fused'](((n+3)//4,),(128,),(addr,self.map,self.cache.view('u4'),q,df,ids,n,R));bb=self.event();bb.synchronize();return self.ms(aa,bb)
  if self.epoch%2:g,d=separated();f=fused()
  else:f=fused();g,d=separated()
  self.previous_pages=pages[:nu]
  return dict(start=start,count=B,group_ms=group_ms,group_wall_ms=group_wall,unique_pages=nu,cold_pages=ncold,reconstruction_ms=prep_ms,cache_policy='pinned FIFO; preceding unit protected through next admission; GPU epoch deduplication; no sorting',chunks=[dict(pages=nu,cold_pages=ncold,fragments=n,admit_ms=0,gather_ms=g,distance_ms=d,fused_ms=f,release_ms=0.,hbf_ms=ncold*4096/3e9)])
 def batch(self,start,B,mode):
  self.active_mode=mode
  result=Engine.batch(self,start,B,mode)
  if self.previous_pages is not None:
   old=self.previous_pages;aa=self.event();self.fast['release_pages'](((len(old)+255)//256,),(256,),(old,self.map,self.pinned,len(old)));bb=self.event();bb.synchronize();result['final_pin_release_ms']=self.ms(aa,bb);self.previous_pages=None
  else:result['final_pin_release_ms']=0.
  assert int(cp.count_nonzero(self.pinned).get())==0,'pin leak'
  return result
