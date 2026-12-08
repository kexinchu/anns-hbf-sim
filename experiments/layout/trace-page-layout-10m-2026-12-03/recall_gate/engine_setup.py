import os,sys,json,time,ctypes as C,resource,hashlib
from pathlib import Path
import numpy as np
D=Path("/dev/shm/kec23008_recall_gate_20261203");P=Path("/home/kec23008/trace-page-layout-10m-2026-12-03");sys.path.insert(0,str(P));from runner import Engine
B=P/'budget_optimizer';T=time.monotonic();times={};N=10000000;NP=(N+2)//3;PAGECAP=65536
m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:N];g=np.memmap(m['graph'],'u4',mode='r',shape=(N,64));q=np.load(P/'train.npy',mmap_mode='r');assert len(q)==100000
engine=Engine(x,g);lib=C.CDLL(str(B/'engine_collect.so'));lib.collect.argtypes=engine.lib.search.argtypes+[C.c_void_p,C.c_uint,C.c_void_p,C.c_uint];lib.reverse_index.argtypes=[C.c_void_p,C.c_void_p,C.c_uint,C.c_void_p,C.c_void_p,C.c_uint]
z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();layout=(perm,inv,3)
def collect(queries,propose=False,threads=4):
 queries=np.ascontiguousarray(queries,'f4');a=np.empty((len(queries),10),'u4');s=np.zeros((len(queries),6),'f8');pages=np.empty((len(queries),PAGECAP),'u4');props=np.full((len(queries),4,4),2**32-1,'u4') if propose else None
 lib.collect(x.ctypes.data,g.ctypes.data,N,m['D'],64,queries.ctypes.data,len(queries),perm.ctypes.data,inv.ctypes.data,3,80,16,1,a.ctypes.data,s.ctypes.data,None,0,threads,pages.ctypes.data,PAGECAP,None if props is None else props.ctypes.data,0 if props is None else 4)
 assert s[:,0].max()<=PAGECAP,'page log truncated'
 return a,s,pages,props

z=np.load(B/'base_stats.npz');baseans=z['answers'];basest=z['stats'];basepages=np.memmap(B/'base_pages.u32','u4',mode='r');qo=np.load(B/'base_query_offsets.npy');post=np.memmap(B/'base_inverted.u32','u4',mode='r');po=np.load(B/'base_page_offsets.npy');ranked=np.load(B/'ranked_candidates.npz');keys=ranked['keys'];supports=ranked['support']
contains=lambda arr,p: (lambda k:k<len(arr) and int(arr[k])==p)(int(np.searchsorted(arr,p)))
def swap(a,b):
 ia=int(inv[a]);ib=int(inv[b]);perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a]
def affected(p1,p2):
 s=set(map(int,np.union1d(post[int(po[p1]):int(po[p1+1])],post[int(po[p2]):int(po[p2+1])])) )
 for qi,pp in dirty.items():
  if contains(pp,p1) or contains(pp,p2):s.add(qi)
  else:s.discard(qi)
 return np.array(sorted(s),'u4')

from common_gt import ExactGT
gt=ExactGT(x,q,D)
