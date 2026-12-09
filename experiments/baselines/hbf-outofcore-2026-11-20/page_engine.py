"""Remote GPU page replay; payload reconstruction is explicitly offline input supply."""
import socket,time,json,ctypes as C
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent; R=20000; CAP=7*1024**3//4096
PAGES0=67383877632//4096; TOTALPAGES=(67383877632+66833600512)//4096
class Engine:
 def __init__(self,positions,cells,counts,offsets):
  self.positions=positions;self.cells=cp.asarray(cells,dtype='u4');self.ends=cp.asarray(np.cumsum(counts[cells],axis=1),dtype='i4');self.offsets=cp.asarray(offsets,dtype='u8')
  self.x=np.load(P/'vectors.npy',mmap_mode='r');self.ids=np.load(P/'ids.npy',mmap_mode='r');self.q=cp.asarray(np.load(P/'queries.npy'));self.ref=np.load(P/'reference_keys.npy')
  self.cache=cp.empty(7*1024**3,'u1');self.buffers=[cp.empty(512*1024**2,'u1') for _ in range(2)]
  assert self.cache.nbytes+sum(x.nbytes for x in self.buffers)==8*1024**3
  self.map=cp.full(TOTALPAGES,-1,'i4');self.requested=cp.zeros(TOTALPAGES,'?')
  old=np.load(P/'prewarm_cache.npy');self.warm=np.where(old>=1<<38,old-(1<<38)+PAGES0,old).astype('u4');assert len(self.warm)==CAP
  self.kmod=cp.RawModule(code=(P/'page_kernels.cu').read_text(),options=('--std=c++17',))
  self.k={name:self.kmod.get_function(name) for name in ['addresses','admit','seed','gather','distance','fused_page','keys']}
  self.lib=C.CDLL(str(P/'libselect.so'));self.lib.select_keys_tiled.argtypes=[C.c_void_p]*4+[C.c_int,C.c_int,C.c_void_p];self.lib.select_keys_tiled.restype=C.c_int
  self.s=cp.cuda.get_current_stream();self.reset()
 def reset(self):
  self.map.fill(-1);self.cachekeys=cp.asarray(self.warm);self.lru=cp.arange(CAP,dtype='i4');self.map[self.cachekeys]=self.lru;self.s.synchronize()
 def event(self):
  e=cp.cuda.Event();e.record();return e
 def ms(self,a,b):return float(cp.cuda.get_elapsed_time(a,b))
 def unit(self,start,B,dist_sep,dist_fused,ids):
  wall=time.perf_counter_ns();e0=self.event();n=B*R
  addr=cp.empty(n,'u8');self.k['addresses'](((R+255)//256,B),(256,),(self.positions[start:start+B],self.cells[start:start+B],self.ends[start:start+B],self.offsets,addr,B,R,PAGES0))
  pair=cp.arange(n,dtype='u8');pages=addr>>12;cross=(addr&4095)+132>4096
  base=(pages<<32)|pair;extra=((pages[cross]+1)<<32)|pair[cross]
  frags=cp.concatenate((base,extra));fp=(frags>>32).astype('u4');frags|=(self.map[fp]<0).astype('u8')<<63
  frags.sort();page=((frags>>32)&0x7fffffff).astype('u4');boundary=cp.concatenate((cp.array([True]),page[1:]!=page[:-1]));starts=cp.flatnonzero(boundary);unique=page[starts];nhit=int(cp.sum(self.map[unique]>=0).get());npages=len(unique)
  self.requested.fill(False);self.requested[unique]=True
  untouched=self.lru[~self.requested[self.cachekeys[self.lru]]];hit_slots=self.map[unique[:nhit]]
  self.lru=cp.concatenate((untouched,hit_slots));assert len(self.lru)==CAP
  cuts=sorted(set(list(range(0,nhit,65536))+list(range(nhit,npages,65536))+[0,nhit,npages]))
  cuts=np.array(cuts,dtype='i8');ext=cp.concatenate((starts,cp.array([len(frags)],dtype=starts.dtype)))
  fragment_cuts=cp.asnumpy(ext[cp.asarray(cuts)]);eg=self.event();eg.synchronize()
  group_ms=self.ms(e0,eg);group_wall=(time.perf_counter_ns()-wall)/1e6
  del pair,pages,cross,base,extra,fp,page,boundary,untouched,hit_slots
  q=self.q[start:start+B];clock=0;chunks=[];reconstruction_ms=0.
  for k in range(len(cuts)-1):
   p0,p1=map(int,cuts[k:k+2]);f0,f1=map(int,fragment_cuts[k:k+2]);nc=p1-p0;miss=nc if p0>=nhit else 0
   ea=self.event()
   if miss:
    self.k['admit'](((nc+255)//256,),(256,),(unique[p0:p1],self.map,self.cachekeys,self.lru,CAP,clock,nc));clock=(clock+nc)%CAP
   eb=self.event();eb.synchronize();admit_ms=self.ms(ea,eb)
   gather_ms=distance_ms=fused_ms=0.
   for lo in range(f0,f1,1024**2):
    hi=min(lo+1024**2,f1);nf=hi-lo;frag=frags[lo:hi];buf=self.buffers[k%2];rawdev=buf[:nf*132].view('u4');compact=buf[:nf*128].view('u4')
    # Offline emulated page image preparation. Never included in HBF/online timings.
    prep=time.perf_counter_ns();pairs=(cp.asnumpy(frag)&np.uint64(0xffffffff)).astype('i8');qi=pairs//R+start;rank=pairs%R
    raw=np.empty((nf,132),'u1');raw[:,:4]=np.asarray(self.ids[qi,rank],dtype='u4').view('u1').reshape(nf,4);raw[:,4:]=self.x[qi,rank]
    rawdev.set(raw.reshape(-1).view('u4'));self.k['seed'](((nf+3)//4,),(128,),(rawdev,frag,addr,self.map,self.cache.view('u4'),nf));self.s.synchronize();reconstruction_ms+=(time.perf_counter_ns()-prep)/1e6
    def touch():self.buffers[(k+1)%2][-32*1024**2:].view('u4')[:] += np.uint32(1)
    if k%2==0:
     touch();a=self.event();self.k['gather'](((nf+3)//4,),(128,),(frag,addr,self.map,self.cache.view('u4'),compact,ids,nf));b=self.event();self.k['distance'](((nf+3)//4,),(128,),(frag,addr,compact,q.view('u4'),dist_sep,nf,R));c=self.event();c.synchronize();gather_ms+=self.ms(a,b);distance_ms+=self.ms(b,c)
     touch();a=self.event();self.k['fused_page'](((nf+3)//4,),(128,),(frag,addr,self.map,self.cache.view('u4'),q.view('u4'),dist_fused,ids,nf,R));b=self.event();b.synchronize();fused_ms+=self.ms(a,b)
    else:
     touch();a=self.event();self.k['fused_page'](((nf+3)//4,),(128,),(frag,addr,self.map,self.cache.view('u4'),q.view('u4'),dist_fused,ids,nf,R));b=self.event();b.synchronize();fused_ms+=self.ms(a,b)
     touch();a=self.event();self.k['gather'](((nf+3)//4,),(128,),(frag,addr,self.map,self.cache.view('u4'),compact,ids,nf));b=self.event();self.k['distance'](((nf+3)//4,),(128,),(frag,addr,compact,q.view('u4'),dist_sep,nf,R));c=self.event();c.synchronize();gather_ms+=self.ms(a,b);distance_ms+=self.ms(b,c)
   chunks.append(dict(pages=nc,cold_pages=miss,fragments=f1-f0,admit_ms=admit_ms,gather_ms=gather_ms,distance_ms=distance_ms,fused_ms=fused_ms,hbf_ms=miss*4096/3e9))
  if clock:self.lru=cp.concatenate((self.lru[clock:],self.lru[:clock]))
  return dict(start=start,count=B,group_ms=group_ms,group_wall_ms=group_wall,unique_pages=npages,cold_pages=npages-nhit,chunks=chunks,reconstruction_ms=reconstruction_ms)
 def batch(self,start,B,mode):
  ds=cp.zeros(B*R,'u4');df=cp.zeros_like(ds);ids=cp.empty_like(ds);units=[]
  for off in range(0,B,8 if mode=='query' else B):
   size=8 if mode=='query' else B;sl=slice(off*R,(off+size)*R)
   units.append(self.unit(start+off,size,ds[sl],df[sl],ids[sl]))
  if getattr(self,'audit_all_scores',False):
   hs=cp.asnumpy(ds).reshape(B,R);hf=cp.asnumpy(df).reshape(B,R);hi=cp.asnumpy(ids).reshape(B,R)
   hostq=cp.asnumpy(self.q[start:start+B]).astype('i4')
   for j in range(B):
    delta=self.x[start+j].astype('i4')-hostq[j];expected=np.sum(delta*delta,axis=1,dtype='u8')
    assert np.array_equal(hs[j],expected) and np.array_equal(hf[j],expected),('all candidate distance audit',start+j)
    assert np.array_equal(hi[j],self.ids[start+j]),('all candidate ID audit',start+j)
  output={}
  for name,dist in [('separate',ds),('fused',df)]:
   keys=cp.empty(B*R,'u8');part=cp.empty((B,790),'u8');out=cp.empty((B,10),'u8');ix=cp.empty((B,790),'i4')
   a=self.event();self.k['keys'](((B*R+255)//256,),(256,),(dist,ids,keys,B*R));b=self.event();assert self.lib.select_keys_tiled(keys.data.ptr,part.data.ptr,out.data.ptr,ix.data.ptr,B,R,self.s.ptr)==0;c=self.event();c.synchronize()
   answer=cp.asnumpy(out);assert np.array_equal(answer,self.ref[start:start+B]),('page result',start,B,mode,name)
   output[name]=dict(key_pack_ms=self.ms(a,b),topk_ms=self.ms(b,c));np.save(P/f'answer_{getattr(self,"answer_tag","")}{mode}_{name}_B{B}_{start}.npy',answer)
  free,total=cp.cuda.runtime.memGetInfo();assert total-free<32*1024**3
  return dict(start=start,B=B,mode=mode,units=units,selection=output,sampled_device_bytes=total-free,raw_budget_bytes=self.cache.nbytes+sum(x.nbytes for x in self.buffers),all_scores_audited=getattr(self,'audit_all_scores',False))
