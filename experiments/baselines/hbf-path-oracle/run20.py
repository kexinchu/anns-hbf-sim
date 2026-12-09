"""Count cold page senses for two frozen nested scalar codes, FP64 squared L2."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[v]='8'
import numpy as np, json, time, struct
from pathlib import Path
root=Path('/home/kec23008/ANNS-Data/LAION10M')
def load(name):
 p=root/name
 with p.open('rb') as f: shape=struct.unpack('<II',f.read(8))
 assert p.stat().st_size==8+4*np.prod(shape)
 return np.memmap(p,'<f4','r',offset=8,shape=shape)
shards=[load(p) for p in ('base.10M.fbin','base.additional.10M.fbin')]; assert any((shards[0][12345]!=shards[1][12345]).tolist()); queries=load('query.10k.fbin')
qi=np.sort(np.random.default_rng(20261112).choice(len(queries),24,replace=False))
q=queries[qi].astype('d'); n=sum(len(s) for s in shards);d=512;k=10
assert n*d*2>16*2**30
# Offline analysis arrays on CPU; only compressed codes, scale and norm metadata resident in target.
lb=np.empty((3,len(q),n),'f4')
top=[[[] for _ in q] for _ in range(3)]
def save_best(dest,score,dist,offset):
 for j,a in enumerate(score):
  ids=np.argpartition(a,k-1)[:k]
  dest[j]=sorted(dest[j]+[(float(a[i]),int(i+offset),float(dist[j,i])) for i in ids])[:k]
def distances(a):
 return np.maximum(0,(a*a).sum(1)[None,:]+(q*q).sum(1)[:,None]-2*(q@a.T))
for si,x in enumerate(shards):
 for lo in range(0,len(x),8192):
  i=sum(len(s) for s in shards[:si])+lo
  chunk=x[lo:lo+8192]; assert np.array_equal(chunk,chunk.astype('f2').astype('f4'))
  a=chunk.astype('d'); exact=distances(a);save_best(top[2],exact,exact,i)
  scale=np.maximum(np.max(abs(a),axis=1),1e-30).astype('f4').astype('d')[:,None]/127
  rep=np.zeros_like(a)
  for lev in range(3):
   rep+=np.clip(np.rint((a-rep)/scale),-127,127)*scale
   estimate=distances(rep);err=np.sqrt(((a-rep)**2).sum(1))
   # Upper round offline error radius to its resident fp32 encoding.
   err=np.nextafter(err.astype('f4'),np.float32(np.inf)).astype('d')
   lower=np.maximum(0,np.sqrt(estimate)-err[None,:]-1e-8)**2
   lower=np.nextafter(lower.astype('f4'),np.float32(-np.inf))
   assert np.all(lower<=exact+1e-10)
   lb[lev,:,i:i+len(a)]=lower
   if lev<2:save_best(top[lev],estimate,exact,i)
   scale=scale/127
  if i%(8192*128)==0: print(i,flush=True)
rows=[]
for lev in (0,):
 for j in range(len(q)):
  anchors={i for _,i,_ in top[lev][j]}; ap={i//4 for i in anchors}
  truth={i for _,i,_ in top[2][j]}
  taus=[max(v for _,_,v in top[lev][j]),top[2][j][-1][0]]
  for kind,tau in zip(['anchor','final'],taus):
   alive=np.flatnonzero(lb[lev,j]<=tau+1e-10)
   keep=np.flatnonzero(lb[lev+1,j]<=tau+1e-10)
   assert truth<=set(alive.tolist()) and truth<=set(keep.tolist())
   # Only refine surviving candidates, not everyone with a tighter-bound anomaly.
   A=set(alive//4)-ap; B=set(np.intersect1d(alive,keep)//4)-ap
   group=np.array(sorted({p//2 for p in A}),dtype=int)
   dr=np.array([sum((2*g+h) in A for h in range(2)) for g in group],dtype=int)
   rf=1+np.array([sum((2*g+h) in B for h in range(2)) for g in group],dtype=int)
   direct=len(ap)+int(dr.sum());ref=len(ap)+int(rf.sum());mix=len(ap)+int(np.minimum(dr,rf).sum())
   # Scratch state already includes all HBM metadata to derive the score bounds.
   rows.append(dict(bits=8*(lev+1),qid=int(qi[j]),tau=kind,anchors=len(ap),groups=len(group),prefer_ref=int((rf<dr).sum()),prefer_direct=int((dr<rf).sum()),ties=int((dr==rf).sum()),direct=direct,refine=ref,query=min(direct,ref),mixed=mix,truth_pages=len({i//4 for i in truth})))
print(json.dumps(dict(shape=[n,d],queries=qi.tolist(),rows=rows)),flush=True)
