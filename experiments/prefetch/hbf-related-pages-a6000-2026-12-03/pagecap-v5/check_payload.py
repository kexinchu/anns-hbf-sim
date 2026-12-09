"""Independent CPU payload/top10 and graph-address causality checks on real traces."""
import json,copy
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
root=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
order=np.memmap(root/'order.u32',dtype=np.uint32,mode='r',shape=(10000000,))
inv=np.memmap(root/'inverse.u32',dtype=np.uint32,mode='r',shape=(10000000,))
graph=np.memmap(root/'graph.u32',dtype=np.uint32,mode='r',shape=(10000000,64))
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype=np.float32,mode='r',shape=(25000000,200))
qs=np.fromfile(P/'queries.f32',dtype=np.float32).reshape(-1,200)
rows=[json.loads(l) for l in (P/'runs.jsonl').open()]
targets=[r for r in rows if r['query']==80 and r['rep']==3 and r['budget']==1024 and r['overlap']==0 and (r['extra'],r['rule']) in [(0,0),(8,0),(8,1),(8,2),(8,3)]]
traces={}
for l in (P/'traces.jsonl').open():
 r=json.loads(l);k=(r['query'],r['extra'],r['rule'],r['overlap'])
 if any(k==(t['query'],t['extra'],t['rule'],t['overlap']) for t in targets):traces.setdefault(k,[]).append(r)
def validate(ws,ex,rule,budget):
 read=set();known={int(inv[j*2500000]//3) for j in range(4)};allids=[]
 for w in ws:
  pages=w['pages'];assert 1<=len(pages)<=1+ex and len(set(pages))==len(pages)
  assert not read.intersection(pages);assert pages[0] in known
  if rule==0:assert set(pages)<=known
  else:
   seed=pages[0];ids=np.asarray(order[seed*3:min(seed*3+3,10000000)])
   pp=np.asarray(inv[np.asarray(graph[ids]).ravel()]//3);pp=pp[pp!=seed]
   unique,count=np.unique(pp,return_counts=True);ix=np.lexsort((unique,-count))[:32];directory=set(map(int,unique[ix]))
   assert set(pages[1:])<=directory
  read.update(pages)
  ids=np.array([int(order[p*3+j]) for p in pages for j in range(3) if p*3+j<10000000])
  allids.extend(ids.tolist());known.update(map(int,np.asarray(inv[np.asarray(graph[ids]).ravel()]//3)))
  if len(read)==budget:break
 assert len(read)==budget
 return np.array(allids)
results=[]
for r in targets:
 k=(r['query'],r['extra'],r['rule'],r['overlap']);ws=traces[k];ids=validate(ws,r['extra'],r['rule'],r['budget'])
 xx=np.asarray(x[ids]);query=qs[r['query']];lane=np.zeros((len(ids),32),np.float32)
 for base in range(0,200,32):
  n=min(32,200-base);lane[:,:n]+=xx[:,base:base+n]*query[base:base+n]
 for offset in (16,8,4,2,1):lane[:,:32-offset]=lane[:,:32-offset]+lane[:,offset:]
 scores=lane[:,0];idx=np.lexsort((ids,-scores))[:10];expected=ids[idx].tolist();assert expected==r['ids'],(k,expected,r['ids'])
 fp64=xx.astype(np.float64)@query.astype(np.float64);err=float(np.max(np.abs(scores-fp64)));assert np.all(np.abs(scores-fp64)<3e-6+np.abs(fp64)*2e-5)
 bad=copy.deepcopy(ws);bad[0]['pages']=[bad[0]['pages'][0]]*2
 try:validate(bad,r['extra'],r['rule'],r['budget'])
 except AssertionError:pass
 else:raise AssertionError('duplicate mutation accepted')
 bad=copy.deepcopy(ws);bad[0]['pages'][0]=3333333
 try:validate(bad,r['extra'],r['rule'],r['budget'])
 except AssertionError:pass
 else:raise AssertionError('unknown demand accepted')
 results.append(dict(config=k,checked_vectors=len(ids),max_fp64_error=err,top10_equal=True,negative_tests=2))
assert len(results)==5,len(results)
(P/'payload_audit.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
