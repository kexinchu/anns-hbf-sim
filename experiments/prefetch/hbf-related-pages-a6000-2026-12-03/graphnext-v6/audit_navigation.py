"""CPU reconstructs actual graph navigation, exact scoring and graph prefetch order."""
import json,sys,collections,copy
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else 'smoke').resolve();root=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
N=10000000
order=np.memmap(root/'order.u32',np.uint32,mode='r',shape=(N,));inv=np.memmap(root/'inverse.u32',np.uint32,mode='r',shape=(N,));graph=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64))
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.fromfile(P/'queries.f32',np.float32).reshape(-1,200)
rows=[json.loads(l) for l in (P/'runs.jsonl').open()];targets=[r for r in rows if r['query']==min(z['query'] for z in rows) and r['rep']==3 and not r['overlap']]
tr=collections.defaultdict(list)
for l in (P/'traces.jsonl').open():
 w=json.loads(l)
 if w['query']==targets[0]['query'] and not w['overlap']:tr[w['query'],w['beam'],w['extra']].append(w)
def ids_on(ps):return np.array([int(order[p*3+j]) for p in ps for j in range(3) if p*3+j<N],dtype=np.int64)
def scores(ids,q):
 xx=np.asarray(x[ids]);lane=np.zeros((len(ids),32),np.float32)
 for base in range(0,200,32):
  n=min(32,200-base);lane[:,:n]+=xx[:,base:base+n]*q[base:base+n]
 for offset in (16,8,4,2,1):lane[:,:32-offset]=lane[:,:32-offset]+lane[:,offset:]
 return lane[:,0]
dir_cache={}
def directory(p):
 if p not in dir_cache:
  dest=np.asarray(inv[np.asarray(graph[ids_on([p])]).ravel()]//3);dest=dest[dest!=p];u,c=np.unique(dest,return_counts=True);idx=np.lexsort((u,-c))[:32];dir_cache[p]=u[idx].tolist()
 return dir_cache[p]
def replay(r,ws):
 beam=r['beam'];read=set();expanded=set();pending=[(int(inv[j*(N//4)]//3),4294967295) for j in range(4)];parent=4294967295;front=[];allps=[p for w in ws for p in w['pages']];allids=ids_on(allps);sc=scores(allids,qs[r['query']]);lookup=dict(zip(map(int,allids),map(float,sc)))
 def next_demand():
  nonlocal pending,parent
  while True:
   while pending:
    p,source=pending.pop(0)
    if p not in read:
     parent=source
     return p
   eligible=[i for i in front if i not in expanded]
   if not eligible:return None
   selected=eligible[:r.get('width',1)];pending=[]
   for node in selected:
    assert int(inv[node]//3) in read;expanded.add(node)
    pending.extend((int(p),node) for p in np.asarray(inv[np.asarray(graph[node])]//3))
 for w in ws:
  demand=next_demand();assert demand==w['pages'][0] and parent==w['parent'];assert len(expanded)==w['expanded']
  expected=[demand];read.add(demand)
  for p in directory(demand):
   if len(expected)>=r['extra']+1:break
   if p not in read:expected.append(p);read.add(p)
  assert expected==w['pages'],(expected,w['pages'])
  front=sorted(front+ids_on(expected).tolist(),key=lambda i:(-lookup[i],i))[:beam]
 assert next_demand() is None,'premature termination'
 assert front[:10]==r['ids'];assert len(expanded)==r['expanded'];assert len(read)==r['pages']
 return dict(query=r['query'],beam=beam,extra=r['extra'],pages=len(read),expanded=len(expanded),full_navigation=True,top10_equal=True)
result=[]
for r in targets:
 ws=tr[r['query'],r['beam'],r['extra']];result.append(replay(r,ws))
# One deliberate illegal demand is rejected by the full-navigation oracle.
r=targets[0];ws=copy.deepcopy(tr[r['query'],r['beam'],r['extra']]);ws[0]['pages'][0]=3333333
try:replay(r,ws)
except AssertionError:pass
else:raise AssertionError('invalid address mutation accepted')
(P/'navigation_audit.json').write_text(json.dumps(dict(cases=result,negative_tests=1),indent=2));print('FULL CPU NAVIGATION PASS',len(result))
