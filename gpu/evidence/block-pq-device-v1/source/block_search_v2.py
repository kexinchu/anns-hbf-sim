"""Logical graph invariant, physical layout-aware full-block traversal. No timing model."""
from collections import OrderedDict
import numpy as np

def layout(graph):
 n=len(graph);seen=np.zeros(n,bool);order=[]
 for root in range(n):
  if seen[root]:continue
  todo=[root];head=0
  while head<len(todo):
   u=todo[head];head+=1
   if seen[u]:continue
   seen[u]=True;order.append(u)
   if len(order)%32==0:break
   todo.extend(int(v) for v in graph[u] if not seen[v])
 return np.asarray(order,dtype=np.int32)

class Store:
 def __init__(self,x,g,order,gpu=False):
  n=len(g);assert np.array_equal(np.sort(order),np.arange(n));self.order=order;self.inv=np.empty(n,np.int32);self.inv[order]=np.arange(n)
  self.x=x[order];self.g=g[order];self.n=n;self.gpu=gpu
  assert np.array_equal(self.g[self.inv],g)
  if gpu:import cupy;self.cp=cupy
 def reset(self):self.cache=OrderedDict();self.reads={'adj':0,'vec':0};self.calls=0;self.evals=0
 def page(self,kind,p):
  key=(kind,p)
  if key in self.cache:
   self.cache.move_to_end(key);return self.cache[key]
  k=32 if kind=='adj' else 8;src=self.g if kind=='adj' else self.x
  rows=src[p*k:(p+1)*k].copy()
  if self.gpu:rows=self.cp.asarray(rows)
  if len(self.cache)==8:self.cache.popitem(last=False)
  self.cache[key]=rows;self.reads[kind]+=1
  return rows
 def neighbors(self,ids):
  return [self.page('adj',int(self.inv[u])//32)[int(self.inv[u])%32].get() if self.gpu else self.page('adj',int(self.inv[u])//32)[int(self.inv[u])%32].copy() for u in ids]
 def score(self,ids,q):
  self.calls+=bool(ids);self.evals+=len(ids);out={};groups={}
  for u in ids:groups.setdefault(int(self.inv[u])//8,[]).append(u)
  for p,us in groups.items():
   rows=self.page('vec',p)[[int(self.inv[u])%8 for u in us]]
   if self.gpu:
    ds=self.cp.sum((rows-self.cp.asarray(q))**2,axis=1).get()
   else:ds=np.sum((rows.astype(np.int64)-q.astype(np.int64))**2,axis=1)
   out.update(zip(us,map(int,ds)))
  return out

def search(store,q,beam,block,trace=False):
 assert beam>=10
 store.reset();scores={};pool={};expanded=set();rounds=0;batches=0;extra=0;history=[]
 def score(ids):
  fresh=sorted(set(map(int,ids))-scores.keys());scores.update(store.score(fresh,q))
 seeds=[0,store.n//4,store.n//2,3*store.n//4];score(seeds);pool={i:scores[i] for i in seeds}
 while rounds<4096:
  candidates=sorted((u for u in pool if u not in expanded),key=lambda u:(scores[u],u))
  if not candidates:break
  u=candidates[0]
  if block:
   p=int(store.inv[u])//32
   front=[int(v) for v in store.order[p*32:min((p+1)*32,store.n)] if int(v) not in expanded]
  else:front=[u]
  if rounds+len(front)>4096:break
  extra+=len(set(front)-pool.keys());score(front)
  # Copy adjacency before vector traffic can evict its frame.
  neighbors=store.neighbors(front);new=set(map(int,np.concatenate(neighbors)));score(new)
  expanded.update(front);rounds+=len(front);batches+=1
  allids=set(pool)|set(front)|new
  keep=sorted(allids,key=lambda z:(scores[z],z))[:beam];pool={i:scores[i] for i in keep}
  if trace:history.append((front,keep,[scores[i] for i in keep]))
 ans=sorted(scores,key=lambda z:(scores[z],z))[:10]
 return dict(answer=ans,rounds=rounds,dependency_batches=batches,adj_reads=store.reads['adj'],vec_reads=store.reads['vec'],hbf_bytes=4096*sum(store.reads.values()),distance_evaluations=store.evals,score_batches=store.calls,extra_outside_beam=extra,truncated=bool([u for u in pool if u not in expanded]),trace=history)
