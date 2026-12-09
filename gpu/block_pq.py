"""Resident deterministic PQ routing and exact-distance block pruning."""
import numpy as np
class PQ:
 def __init__(self,codes,centroids,gpu=False):
  assert codes.ndim==2 and codes.shape[1]==16 and codes.dtype==np.uint8
  assert centroids.shape==(16,256,8)
  self.gpu=gpu;self.centroids=centroids
  if gpu:
   import cupy as cp
   self.xp=cp;self.codes=cp.asarray(codes)
  else:self.xp=np;self.codes=codes
 def begin(self,q):
  lut=np.rint(np.sum((self.centroids.astype('float64')-q.reshape(16,1,8))**2,axis=2)*256).astype('int64')
  assert np.all(lut>=0)
  self.lut=self.xp.asarray(lut);self.evals=0;self.calls=0
 def score(self,ids):
  if not ids:return {}
  self.evals+=len(ids);self.calls+=1;xp=self.xp
  c=self.codes[xp.asarray(ids)];ds=xp.sum(self.lut[xp.arange(16)[None,:],c],axis=1,dtype=xp.int64)
  if self.gpu:ds=ds.get()
  return dict(zip(ids,map(int,ds)))

def search(store,pq,q,beam,k,trace=False):
 assert beam>=10 and k in (0,1,2,5)
 store.reset();pq.begin(q);approx={};exact={};results={};pool={};expanded=set();history=[];rounds=batches=0;pruned=0
 def route(ids):
  new=sorted(set(map(int,ids))-approx.keys());approx.update(pq.score(new))
 def full(ids):
  new=sorted(set(ids)-exact.keys());exact.update(store.score(new,q))
 seeds=[0,store.n//4,store.n//2,3*store.n//4];route(seeds);pool={i:approx[i] for i in seeds}
 while rounds<8192:
  active=sorted((u for u in pool if u not in expanded),key=lambda i:(approx[i],i))
  if not active:break
  u=active[0];p=int(store.inv[u])//6
  # Fetch target page even if score cache already contains target.
  store.page('packed',p)
  if k:
   candidates=[int(v) for v in store.order[p*6:min((p+1)*6,store.n)] if int(v) not in expanded and int(v)!=u]
   full([u]+candidates);extra=sorted(candidates,key=lambda i:(exact[i],i))[:k];pruned+=len(candidates)-len(extra)
  else:full([u]);extra=[]
  front=[u]+extra
  if rounds+len(front)>8192:break
  neighbors=store.neighbors(front);new=set(map(int,np.concatenate(neighbors)));route(new|set(front))
  expanded.update(front);results.update({i:exact[i] for i in front});rounds+=len(front);batches+=1
  keep=sorted(set(pool)|set(front)|new,key=lambda i:(approx[i],i))[:beam];pool={i:approx[i] for i in keep}
  if trace:history.append((front,keep,[approx[i] for i in keep]))
 answer=sorted(results,key=lambda i:(results[i],i))[:10]
 return dict(answer=answer,rounds=rounds,dependency_batches=batches,hbf_pages=sum(store.reads.values()),hbf_bytes=4096*sum(store.reads.values()),exact_evaluations=store.evals,pq_evaluations=pq.evals,pq_batches=pq.calls,pruned_nodes=pruned,truncated=any(i not in expanded for i in pool),trace=history)
