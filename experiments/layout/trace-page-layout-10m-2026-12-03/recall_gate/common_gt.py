import time,json
from pathlib import Path
import numpy as np
import faiss
faiss.omp_set_num_threads(4)
class ExactGT:
 def __init__(self,x,q,D):
  self.x=x;self.q=q;self.D=D;self.index=None;self.cache={};self.seconds=0.;self.queries=0;self.build_seconds=0.
  p=D/'training_gt_cache.npz'
  if p.exists():
   z=np.load(p);self.cache={int(i):a for i,a in zip(z['query_ids'],z['ids'])}
 def get(self,ids):
  ids=np.array(ids,dtype='i8');missing=[int(i) for i in np.unique(ids) if int(i) not in self.cache]
  if missing:
   t=time.monotonic()
   if self.index is None:
    self.index=faiss.IndexFlatIP(self.x.shape[1])
    for lo in range(0,len(self.x),1000000):self.index.add(np.asarray(self.x[lo:lo+1000000]))
    self.build_seconds+=time.monotonic()-t;t=time.monotonic()
   for lo in range(0,len(missing),128):
    ii=missing[lo:lo+128];ds,aa=self.index.search(np.ascontiguousarray(self.q[ii]),10)
    for i,a in zip(ii,aa):self.cache[i]=a.copy()
   self.seconds+=time.monotonic()-t;self.queries+=len(missing);self.save()
  return np.array([self.cache[int(i)] for i in ids],dtype='i8').reshape(-1,10)
 def save(self):
  ids=sorted(self.cache);np.savez(self.D/'training_gt_cache.npz',query_ids=ids,ids=np.array([self.cache[i] for i in ids],dtype='i8').reshape(-1,10))
 def delta(self,ids,old,new):
  changed=np.any(np.sort(old,axis=1)!=np.sort(new,axis=1),axis=1);idx=np.flatnonzero(changed);truth=self.get(ids[idx]);before=np.sum((old[idx,:,None]==truth[:,None,:]).any(2),axis=1);after=np.sum((new[idx,:,None]==truth[:,None,:]).any(2),axis=1);dh=np.zeros(len(ids),dtype='i8');dh[idx]=after-before
  return dh,[dict(query=int(ids[j]),before_hits=int(b),after_hits=int(a),delta_hits=int(a-b),old_answers=old[j].tolist(),new_answers=new[j].tolist()) for j,b,a in zip(idx,before,after)]
