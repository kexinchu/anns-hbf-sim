import os,socket,time,json,ctypes as C,gc,collections
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent;layout=json.loads((P/'layout_complete.json').read_text());order=np.fromfile(P/'order.u32',dtype='u4');inverse=np.fromfile(P/'inverse.u32',dtype='u4');back=np.memmap(layout['backing'],dtype='u1',mode='r').reshape(-1,4096)
cp.get_default_memory_pool().set_limit(size=1024*1024**2)
lib=C.CDLL(str(P/'controller.so'));V=C.c_void_p;I=C.c_int
lib.create.argtypes=[I,I,I,I,I,V,V];lib.create.restype=V;lib.destroy.argtypes=[V]
for name,args in [('seeds',[V,V,V]),('accept',[V,I,V,V,V]),('expand',[V,V,V]),('block_results',[V,I,V,V,V,V,V]),('neighbors',[V,I,V,V,V,V]),('answers',[V,V,V]),('extras',[V,I,V,V,V,V])]:getattr(lib,name).argtypes=args
lib.final_candidates.argtypes=[V,I,V,V]
mod=cp.RawModule(code=(P/'gpu_tensor.cu').read_text(),options=('--std=c++17',));fill=mod.get_function('fill_pages');dist=mod.get_function('distance');pack=mod.get_function('pack_grouped');gem=C.CDLL(str(P/'gemm_tensor.so'));gem.init();gem.gemm_m.argtypes=[V,V,V,I,I,V]
cent=cp.asarray(np.load(P/'centroids.bf16.npy'));dinv=cp.asarray(inverse);stream=cp.cuda.get_current_stream()
codes=cp.asarray(np.memmap(P/'pq_codes.u8',dtype='u1',mode='r',shape=(10000000,25))) if (P/'pq_complete.json').exists() else None
pqcent=cp.asarray(np.load(P/'pq_centroids.npy')) if codes is not None else None
lutkernel=mod.get_function('make_lut');adc=mod.get_function('adc')
def ptr(x):return x.ctypes.data
def event(fn):
 a=cp.cuda.Event();z=cp.cuda.Event();a.record();v=fn();z.record();z.synchronize();return float(cp.cuda.get_elapsed_time(a,z)),v
class Cache:
 def __init__(self,mb=512):
  self.cap=mb*256;self.host=np.empty((self.cap,4096),'u1');self.dev=cp.empty((self.cap,4096),'u1');self.table=cp.full(len(back),-1,'i4');self.lru=collections.OrderedDict();self.pin=cp.cuda.alloc_pinned_memory(32*1024**2);self.staging=np.frombuffer(self.pin,'u1',count=32*1024**2).reshape(-1,4096);self.upload=cp.empty_like(self.staging);self.misses=0;self.requests=0
 def reset(self):self.lru.clear();self.table.fill(-1);self.misses=0;self.requests=0
 def ensure(self,pp):
  pp=np.unique(pp).astype('i4');assert len(pp)<=self.cap;self.requests+=len(pp);missing=[];slots=[];t=time.perf_counter()
  for p in pp:
   p=int(p)
   if p in self.lru:self.lru.move_to_end(p)
  for p in pp:
   p=int(p)
   if p in self.lru:continue
   if len(self.lru)<self.cap:s=len(self.lru)
   else:old,s=self.lru.popitem(last=False)
   self.lru[p]=s;missing.append(p);slots.append(s)
  for off in range(0,len(missing),8192):
   ps=np.array(missing[off:off+8192],'i4');ss=np.array(slots[off:off+8192],'i4');n=len(ps);np.take(back,ps,axis=0,out=self.staging[:n]);self.host[ss]=self.staging[:n];self.upload[:n].set(self.staging[:n]);dp=cp.asarray(ps);ds=cp.asarray(ss);fill((n,),(256,),(self.upload,self.dev,ds,dp,self.table,n))
  stream.synchronize();self.misses+=len(missing);return (time.perf_counter()-t)*1000,np.array(missing,'u4'),len(pp)
 def adjacency(self,vid):
  pos=inverse[vid];pp=pos//64*11+7+(pos%64)//16;ms,miss,n=self.ensure(pp);slots=np.array([self.lru[int(p)] for p in pp]);adj=self.host[slots].view('u4').reshape(-1,16,64)[np.arange(len(vid)),pos%16].copy();return adj,ms,miss,n
cache=Cache()
def rawpages(vid):
 pos=inverse[vid].astype('i8');base=(pos//64)*11;st=(pos%64)*416;return np.r_[base+st//4096,base+(st+399)//4096].astype('u4')
def bf16(q):
 z=np.zeros((len(q),208),'u2');v=np.array(q,copy=True).view('u4');z[:,:200]=((v+0x7fff+((v>>16)&1))>>16).astype('u2');return z

def run(q,L=128,W=4,mode='vector',r=4,cold=True,trace=False,max_rounds=1024):
 if cold:cache.reset()
 B=len(q);isblock=int(mode in ('block','blockpq'));ispq=mode in ('blockpq','vectorpq');assert B<=512 and (isblock or B<=64)
 cm={'vector':0,'page':0,'block':1,'blockpq':2,'vectorpq':3}[mode]
 c=lib.create(B,L,W,cm,r,ptr(order),ptr(inverse));cap=max(B*W*64*64,B*max(L,64)*24);oq=np.empty(cap,'i4');oi=np.empty(cap,'u4');dq=cp.asarray(bf16(q));wall=time.perf_counter();io=0.;distance=0.;gather=0.;evaluated=0;phases=[];hits0=cache.requests;miss0=cache.misses;steps=0;block_tasks=0;unique_blocks=0;adjreads=0
 lut=None
 if ispq:
  assert codes is not None;lut=cp.empty((B,25,256),'f4');distance,_=event(lambda:lutkernel(((B*25*256+255)//256,),(256,),(dq,pqcent,lut,B)))
 def nav(hq,hi):
  nonlocal io,distance,evaluated
  if not isblock and mode=='page':
   eq=[];ei=[]
   for qq,v in zip(hq,hi):
    pos=int(inverse[v]);b=pos//64;st=(pos%64)*416
    for pg in set([st//4096,(st+399)//4096]):
     lo=(pg*4096+415)//416;hirow=min(63,((pg+1)*4096-400)//416)
     for local in range(lo,hirow+1):eq.append(qq);ei.append(order[b*64+local])
   eq=np.array(eq,'i4');ei=np.array(ei,'u4');n=lib.extras(c,len(eq),ptr(eq),ptr(ei),ptr(oq),ptr(oi));hq=np.r_[hq,oq[:n]].astype('i4');hi=np.r_[hi,oi[:n]].astype('u4')
  pages=np.empty(0,'u4');req=0
  if not isblock and not ispq:
   ms,pages,req=cache.ensure(rawpages(hi));io+=ms
  aq=cp.asarray(hq);ai=cp.asarray(hi);out=cp.empty(len(hi),'f4')
  if ispq:ms,_=event(lambda:adc(((len(hi)+255)//256,),(256,),(codes,lut,aq,ai,out,len(hi))))
  else:ms,_=event(lambda:dist(((len(hi)+7)//8,),(256,),(cache.dev,cache.table,dinv,cent,dq,aq,ai,out,len(hi),isblock)))
  distance+=ms;evaluated+=len(hi);scores=out.get();lib.accept(c,len(hi),ptr(hq),ptr(hi),ptr(scores))
  if trace:phases.append(dict(kind='centroid' if isblock else 'vector',miss_pages=pages.tolist(),requests=req,compute_ms=ms,pairs=len(hi)))
 n=lib.seeds(c,ptr(oq),ptr(oi));nav(oq[:n].copy(),oi[:n].copy())
 while steps<max_rounds:
  n=lib.expand(c,ptr(oq),ptr(oi))
  if not n:break
  steps+=1;hq=oq[:n].copy();hi=oi[:n].copy()
  if isblock:
   block_tasks+=n;unique_blocks+=len(np.unique(hi));pp=(np.unique(hi).astype('i8')[:,None]*11+np.arange(7)).ravel();ms,missing,req=cache.ensure(pp);io+=ms
   qpad=np.full((n,8),-1,'i4');qpad[:,0]=hq;aq=cp.asarray(qpad);ai=cp.asarray(hi);xx=cp.empty((n,64,208),'u2');qq=cp.empty((n,8,208),'u2');scores=cp.empty((n,8,64),'f4');gm,_=event(lambda:pack((n,),(256,),(cache.dev,cache.table,dq,aq,ai,xx,qq,n,8)));gather+=gm
   dm,status=event(lambda:gem.gemm_m(xx.data.ptr,qq.data.ptr,scores.data.ptr,n,8,stream.ptr));assert status==0,status;distance+=dm;evaluated+=n*64;values=np.ascontiguousarray(scores[:,0,:].get());nr=lib.block_results(c,n,ptr(hq),ptr(hi),ptr(values),ptr(oq),ptr(oi));hq=oq[:nr].copy();hi=oi[:nr].copy()
   if trace:phases.append(dict(kind='block',miss_pages=missing.tolist(),requests=req,compute_ms=dm,gather_ms=gm,pairs=n*64,blocks=n,unique_blocks=len(np.unique(ai.get()))))
  adj,ms,missing,req=cache.adjacency(hi);io+=ms;adjreads+=len(hi)
  if trace:phases.append(dict(kind='adjacency',miss_pages=missing.tolist(),requests=req,compute_ms=0,parents=len(hi)))
  n=lib.neighbors(c,len(hi),ptr(hq),ptr(adj),ptr(oq),ptr(oi))
  if n:nav(oq[:n].copy(),oi[:n].copy())
 ans=np.empty((B,10),'u4');rounds=np.empty(B,'i4');lib.answers(c,ptr(ans),ptr(rounds))
 if mode=='vectorpq':
  n=lib.final_candidates(c,min(L,256),ptr(oq),ptr(oi));hq=oq[:n].copy();hi=oi[:n].copy();ms,missing,req=cache.ensure(rawpages(hi));io+=ms;aq=cp.asarray(hq);ai=cp.asarray(hi);score=cp.empty(n,'f4');dm,_=event(lambda:dist(((n+7)//8,),(256,),(cache.dev,cache.table,dinv,cent,dq,aq,ai,score,n,0)));distance+=dm;ss=score.get();evaluated+=n
  for qq in range(B):
   ix=np.flatnonzero(hq==qq);ans[qq]=hi[ix[np.argsort(-ss[ix],kind='stable')[:10]]]
  if trace:phases.append(dict(kind='rerank',miss_pages=missing.tolist(),requests=req,compute_ms=dm,pairs=n))
 lib.destroy(c);elapsed=(time.perf_counter()-wall)*1000
 free,total=cp.cuda.runtime.memGetInfo();hot_cpu=512*1024**2+32*1024**2+order.nbytes+inverse.nbytes+cap*8+B*((156250 if isblock else 10000000)+7)//8+20*1024**2
 assert total-free+hot_cpu<=2*1024**3,(total-free,hot_cpu)
 return ans,dict(mode=mode,L=L,W=W,r=r,B=B,wall_ms=elapsed,feed_ms=io,without_feed_ms=elapsed-io,gpu_distance_ms=distance,gpu_gather_ms=gather,rounds=rounds.tolist(),truncated=steps>=max_rounds,miss_pages=cache.misses-miss0,page_requests=cache.requests-hits0,distance_pairs=evaluated,block_tasks=block_tasks,unique_blocks_per_wave_sum=unique_blocks,adjacency_vectors=adjreads,gpu_bytes=total-free,charged_cpu_bytes=hot_cpu,phases=phases)
