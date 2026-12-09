"""Independent CPU full navigation oracle (not a future trace for search)."""
import json,collections,copy
from pathlib import Path
import numpy as np
P=Path('.');root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');N=10000000
order=np.memmap(root/'order.u32',np.uint32,mode='r',shape=(N,));inv=np.memmap(root/'inverse.u32',np.uint32,mode='r',shape=(N,));graph=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64))
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.fromfile(P/'queries.f32',np.float32).reshape(-1,200)
rows=[json.loads(l) for l in (P/'native_all.jsonl').open()]
def ids_on(ps):return np.asarray([int(order[p*3+j]) for p in ps for j in range(3) if p*3+j<N],np.int64)
def scores(ids,q):
 xx=np.asarray(x[ids]);lane=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);lane[:,:n]+=xx[:,b:b+n]*q[b:b+n]
 for o in (16,8,4,2,1):lane[:,:32-o]=lane[:,:32-o]+lane[:,o:]
 return lane[:,0]
cache={}
def directory(p):
 if p not in cache:
  dest=np.asarray(inv[np.asarray(graph[ids_on([p])]).ravel()]//3);dest=dest[dest!=p];u,c=np.unique(dest,return_counts=True);cache[p]=u[np.lexsort((u,-c))[:32]].tolist()
 return cache[p]
def replay(r):
 read=set();expanded=set();front=[];demand=set(int(inv[j*(N//4)]//3) for j in range(4));totald=0
 for wave in r['waves']:
  expected=set(demand);totald+=len(demand)
  for p in demand:
   eligible=[v for v in directory(p) if v not in read and v not in demand]
   expected.update(eligible[:r['k']])
  assert len(wave)==len(set(wave)) and set(wave)==expected,(r['query'],r['k'],'bad page set')
  assert not read.intersection(expected);read.update(expected)
  ids=ids_on(sorted(expected));ss=scores(ids,qs[r['query']]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda a:(-a[0],a[1]))[:128]
  chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen)
  demand=set(map(int,(inv[np.asarray(graph[chosen]).ravel()]//3).tolist()))-read if chosen else set()
  # A navigation step can have zero newly read pages; continue as GPU does.
  while chosen and not demand:
   chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen)
   demand=set(map(int,(inv[np.asarray(graph[chosen]).ravel()]//3).tolist()))-read if chosen else set()
 assert not chosen and not demand,'early termination'
 assert [i for _,i in front[:10]]==r['ids'],'answer mismatch'
 assert len(read)==r['pages'] and totald==r['demand_pages']
 return dict(query=r['query'],k=r['k'],pages=len(read),rounds=len(r['waves']),CPU_exact_top10_equal=True)
targets=[r for r in rows if r['rep']==0 and (r['query']==80 or (r['query']==86 and r['k'] in (0,4)))];results=[]
for r in targets:
 results.append(replay(r));print('PASS',r['query'],r['k'],flush=True)
bad=copy.deepcopy(targets[0]);bad['waves'][0][0]=3333333
try:replay(bad)
except AssertionError:pass
else:raise AssertionError('bad page accepted')
Path('navigation_audit.json').write_text(json.dumps(dict(cases=results,invalid_page_rejected=True),indent=2))
