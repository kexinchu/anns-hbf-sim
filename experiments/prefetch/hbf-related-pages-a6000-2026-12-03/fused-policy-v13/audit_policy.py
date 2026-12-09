import json,collections,copy
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');N=10000000
order=np.memmap(root/'order.u32',np.uint32,mode='r',shape=(N,));inv=np.memmap(root/'inverse.u32',np.uint32,mode='r',shape=(N,));graph=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64))
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.fromfile(P/'queries.f32',np.float32).reshape(-1,200)
rows=[json.loads(l) for l in (P/'smoke.jsonl').open()];waves=collections.defaultdict(list)
for l in (P/'smoke-waves.jsonl').open():
 w=json.loads(l);waves[w['query'],w['k']].append(w)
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
  dest=np.asarray(inv[np.asarray(graph[ids_on([p])]).ravel()]//3);dest=dest[dest!=p];u,c=np.unique(dest,return_counts=True);ix=np.lexsort((u,-c))[:32];cache[p]=[(int(u[i]),int(c[i])) for i in ix]
 return cache[p]
def replay(r,ws):
 read=set();expanded=set();front=[];demand=set(int(inv[j*(N//4)]//3) for j in range(4));totald=0;chosen=[];roundno=0;policy=r['k'];pref=set();referenced=set();pexp=0
 def next_demand():
  nonlocal chosen,roundno,pexp
  roundno+=1;chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen)
  pexp+=sum(int(inv[i]//3) in pref for i in chosen)
  dest=set(map(int,(inv[np.asarray(graph[chosen]).ravel()]//3).tolist())) if chosen else set()
  referenced.update(dest&pref)
  return dest-read
 for w in ws:
  assert w['round']==roundno and w['nd']==len(demand),'round/demand mismatch'
  assert set(w['pages'][:w['nd']])==demand,'demand prefix mismatch'
  expected=set(demand);totald+=len(demand)
  if policy==1:
   for p in demand:
    eligible=[v for v,_ in directory(p) if v not in read and v not in demand];expected.update(eligible[:1])
  elif policy>=8:
   if roundno:
    anchors=set(map(int,(inv[np.asarray(graph[chosen[:1 if policy==8 else 4]]).ravel()]//3).tolist()))&demand
    for p in anchors:
     eligible=[v for v,_ in directory(p) if v not in read and v not in demand];expected.update(eligible[:1])
  elif policy>=2:
   budget=32 if policy in (2,4) else 128
   if policy==6 and roundno>2:budget=0
   if policy==7:budget=0 if roundno==0 else min(128,len(demand)//256*32)
   weights={p:1 if roundno==0 else 0 for p in demand}
   if roundno:
    for rank,i in enumerate(chosen):
     for p in (inv[graph[i]]//3).tolist():
      if p in weights:weights[p]=max(weights[p],64-rank)
   votes=collections.Counter()
   if budget:
    for p in demand:
     for v,c in directory(p):
      if v not in read and v not in demand:votes[v]+=c*(weights[p] if policy>=4 else 1)
    expected.update(sorted(votes,key=lambda v:(-votes[v],v))[:budget])
  assert len(w['pages'])==len(set(w['pages'])) and set(w['pages'])==expected,(r['query'],policy,roundno,'wrong selected pages')
  assert not read.intersection(expected);pref.update(expected-demand);read.update(expected)
  ids=ids_on(sorted(expected));ss=scores(ids,qs[r['query']]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda a:(-a[0],a[1]))[:128]
  demand=next_demand()
  while chosen and not demand:demand=next_demand()
 assert not chosen and not demand,'early termination'
 assert [i for _,i in front[:10]]==r['ids'],'answer mismatch'
 assert len(read)==r['pages'] and totald==r['demand_pages']
 assert pexp==r['pref_expanded'] and len(referenced)==r['pref_referenced'],'diagnostic mismatch'
 return dict(query=r['query'],policy=policy,pages=len(read),rounds=len(ws),CPU_exact_top10_equal=True,all_policy_choices_equal=True)
results=[]
for r in rows:results.append(replay(r,waves[r['query'],r['k']]));print('PASS',r['query'],r['k'],flush=True)
bad=copy.deepcopy(waves[80,2]);bad[0]['pages'][-1]=3333333
try:replay(next(r for r in rows if r['k']==2),bad)
except AssertionError:pass
else:raise AssertionError('bad page accepted')
old=[json.loads(l) for l in Path('/dev/shm/hbf-merge-v10-20261204/native_all.jsonl').open()]
for r in rows:
 if r['k'] in (0,1):
  ref=next(x for x in old if x['rep']==0 and x['query']==r['query'] and x['k']==r['k'])
  assert all(r[f]==ref[f] for f in ('ids','pages','demand_pages','rounds','recall'))
  assert all(set(w['pages'])==set(v) for w,v in zip(waves[r['query'],r['k']],ref['waves']))
(P/'audit.json').write_text(json.dumps(dict(cases=results,invalid_page_rejected=True,legacy_exact_match=True),indent=2))
