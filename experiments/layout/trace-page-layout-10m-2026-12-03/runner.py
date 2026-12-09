"""Closed-loop algorithm/IO screen. CPU times are not HBF or GPU predictions."""
import ctypes as C
import hashlib,json,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
U=np.uint32;PTR=C.c_void_p
class Engine:
 def __init__(self,x,g):
  self.x=np.asarray(x);self.g=np.asarray(g);self.n,self.d=x.shape;self.degree=g.shape[1]
  self.lib=C.CDLL(str(P/'engine.so'))
  self.lib.search.argtypes=[PTR,PTR,C.c_uint,C.c_uint,C.c_uint,PTR,C.c_uint,PTR,PTR,C.c_uint,C.c_uint,C.c_uint,C.c_int,PTR,PTR,PTR,C.c_uint,C.c_int]
  self.lib.pack.argtypes=[PTR,C.c_uint,C.c_uint,C.c_uint,PTR,PTR,PTR,PTR,PTR]
 def pack(self,cap,order=None,off=None,targets=None):
  perm=np.empty(self.n,U);inv=np.empty(self.n,U)
  ptr=lambda a:None if a is None else a.ctypes.data
  self.lib.pack(self.g.ctypes.data,self.n,self.degree,cap,ptr(order),ptr(off),ptr(targets),perm.ctypes.data,inv.ctypes.data)
  assert np.array_equal(np.sort(perm),np.arange(self.n,dtype=U))
  assert np.array_equal(inv[perm],np.arange(self.n,dtype=U))
  return perm,inv
 def run(self,q,layout,L=128,width=4,extra=True,tracecap=0,threads=8):
  q=np.ascontiguousarray(q,dtype='f4');perm,inv,cap=layout
  ans=np.empty((len(q),10),U);stats=np.zeros((len(q),6),'f8')
  trace=np.full((len(q),tracecap),2**32-1,U) if tracecap else None
  t=time.monotonic()
  self.lib.search(self.x.ctypes.data,self.g.ctypes.data,self.n,self.d,self.degree,q.ctypes.data,len(q),perm.ctypes.data,inv.ctypes.data,cap,L,width,int(extra),ans.ctypes.data,stats.ctypes.data,None if trace is None else trace.ctypes.data,tracecap,threads)
  elapsed=time.monotonic()-t
  if tracecap:assert stats[:,4].max()<=tracecap,'Trace truncated; must rerun with larger buffer'
  return ans,stats,trace,elapsed

def summary(a,s,gt,seconds):
 recall=np.array([len(set(map(int,x))&set(map(int,y)))/10 for x,y in zip(a,gt)])
 return dict(recall=float(recall.mean()),pages=float(s[:,0].mean()),read_bytes=float(s[:,0].mean()*4096),rounds=float(s[:,1].mean()),scored=float(s[:,2].mean()),page_mate_scored=float(s[:,3].mean()),expanded=float(s[:,4].mean()),max_page_cache_bytes=float(s[:,5].max()),p95_rounds=float(np.quantile(s[:,1],.95)),cpu_reference_wall_seconds=seconds)

def main():
 assert not (P/'final.json').exists(),'Do not overwrite completed study'
 meta=json.loads((P/'inputs.json').read_text());n=meta['N'];d=meta['D'];cap=3
 x=np.memmap(meta['base'],dtype='f4',mode='r',shape=(25_000_000,d))[:n]
 g=np.memmap(meta['graph'],dtype='u4',mode='r',shape=(n,64));engine=Engine(x,g)
 original=np.arange(n,dtype=U);bnpp,bnpi=engine.pack(cap)
 layouts={'original':(original,original,cap),'graph_bnp':(bnpp,bnpi,cap)}
 train=np.load(P/'train.npy',mmap_mode='r');val=np.load(P/'validation.npy');test=np.load(P/'test.npy');gt=np.load(P/'gt.npz')['ids']
 paths=[];training_stats=[];train_seconds=0
 for start in range(0,len(train),1000):
  f=P/f'train_trace_{start:06}.npz'
  if f.exists():
   z=np.load(f);tr=z['trace'];st=z['stats'];elapsed=float(z['seconds'])
  else:
   _,st,tr,elapsed=engine.run(train[start:start+1000],layouts['graph_bnp'],tracecap=1024)
   np.savez_compressed(f,trace=tr,stats=st,seconds=elapsed)
  paths.append(tr);training_stats.append(st);train_seconds+=elapsed
  print('TRAIN',start+len(tr),'seconds',train_seconds,flush=True)
 trace=np.concatenate(paths);st=np.concatenate(training_stats);del paths
 valid=trace<n;freq=np.bincount(trace[valid],minlength=n)
 # Symmetric, temporal co-expansion edges; integer reciprocal-gap weights.
 keys=[];weights=[]
 for gap in range(1,9):
  a=trace[:,:-gap];b=trace[:,gap:];ok=(a<n)&(b<n)&(a!=b)
  aa=a[ok].astype('u8');bb=b[ok].astype('u8');key=np.minimum(aa,bb)*n+np.maximum(aa,bb)
  k,c=np.unique(key,return_counts=True);keys.append(k);weights.append(c*(840//gap))
  print('EDGES',gap,len(k),flush=True)
 keys=np.concatenate(keys);weights=np.concatenate(weights);idx=np.argsort(keys);keys=keys[idx];weights=weights[idx]
 starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1];w=np.add.reduceat(weights,starts);k=keys[starts]
 a=(k//n).astype(U);b=(k%n).astype(U);src=np.r_[a,b];dst=np.r_[b,a];w=np.r_[w,w]
 idx=np.lexsort((dst,-w,src));src=src[idx];dst=dst[idx]
 off=np.r_[0,np.cumsum(np.bincount(src,minlength=n),dtype='u8')].astype('u8')
 order=np.lexsort((np.arange(n),-freq)).astype(U)
 lp,li=engine.pack(cap,order,off,dst);layouts['train_paths']=(lp,li,cap)
 coverage=dict(training_queries=len(train),training_expansions=int(st[:,4].sum()),distinct_expanded=int((freq>0).sum()),fraction_nodes_expanded=float((freq>0).mean()),training_seconds=train_seconds)
 (P/'training.json').write_text(json.dumps(coverage,indent=2))
 for name,(p,i,_) in layouts.items():np.savez(P/f'layout_{name}.npz',perm=p,inv=i)
 valrows=[];selected={}
 for name,layout in layouts.items():
  def measure(L):
   ans,stats,_,elapsed=engine.run(val,layout,L=L)
   np.savez(P/f'val_{name}_L{L}.npz',answers=ans,stats=stats)
   row=dict(layout=name,L=L,**summary(ans,stats,gt[:len(val)],elapsed));valrows.append(row);print('VAL',json.dumps(row),flush=True)
   return row
  for L in (64,128,256,512):measure(L)
  # Refine the recall crossing before examining any held-out test result.
  local=[r for r in valrows if r['layout']==name]
  if not any(r['recall']>=.95 for r in local):
   for L in (1024,2048):
    if measure(L)['recall']>=.95:break
  local=[r for r in valrows if r['layout']==name]
  passing=[r['L'] for r in local if r['recall']>=.95]
  if passing:
   hi=min(passing);lo=max([r['L'] for r in local if r['L']<hi and r['recall']<.95]+[16])
   while hi-lo>8:
    mid=(lo+hi)//2;r=measure(mid)
    if r['recall']>=.95:hi=mid
    else:lo=mid
  eligible=[r for r in valrows if r['layout']==name and r['recall']>=.95]
  selected[name]=min(eligible,key=lambda r:(r['pages'],r['rounds'],r['L']))['L'] if eligible else None
 (P/'selection.json').write_text(json.dumps(dict(target=.95,validation=valrows,selected=selected),indent=2))
 rows=[]
 for name,layout in layouts.items():
  # Same-parameter diagnostic is predeclared, independent of test outcomes.
  for L in sorted({128,selected[name]}-{None}):
   ans,stats,_,elapsed=engine.run(test,layout,L=L)
   np.savez(P/f'test_{name}_L{L}.npz',answers=ans,stats=stats)
   row=dict(layout=name,L=L,selected=L==selected[name],**summary(ans,stats,gt[len(val):],elapsed));rows.append(row);print('TEST',json.dumps(row),flush=True)
 # Exact logical search must be layout invariant when page-mate admission is off.
 ref=None
 for name,layout in layouts.items():
  ans,_,_,_=engine.run(test[:32],layout,extra=False)
  if ref is None:ref=ans
  else:assert np.array_equal(ref,ans),'layout changed node-only logical search'
 out=dict(training=coverage,validation=valrows,selection=selected,test=rows,node_only_invariance=True,physical_HBF_measured=False,GPU_search_measured=False,scope='10M closed-loop CPU algorithm/IO screen; no device timing model')
 (P/'final.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
