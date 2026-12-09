"""Independent CPU graph navigation and graph-derived page proposal audit."""
import json,collections,copy
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');N=10000000
order=np.memmap(root/'order.u32',np.uint32,mode='r',shape=(N,));inv=np.memmap(root/'inverse.u32',np.uint32,mode='r',shape=(N,));graph=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64))
x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.fromfile(P/'queries.f32',np.float32).reshape(-1,200)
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
 read=set();expanded=set();front=[];allids=ids_on([p for w in ws for p in w['pages']]);lookup=dict(zip(map(int,allids),map(float,scores(allids,qs[r['query']]))));index=0
 demand=set(int(inv[j*(N//4)]//3) for j in range(4));chosen=[]
 for step in range(2048):
  if demand:
   w=ws[index];index+=1
   assert chosen==w['chosen'],('chosen',step)
   blocked=read|demand;extra=set()
   for a in demand:extra.update([p for p in directory(a) if p not in blocked][:r['k']])
   expected=sorted(demand)+sorted(extra)
   assert w['ndemand']==len(demand) and expected==w['pages'],('pages',step)
   read.update(expected);front=sorted(front+ids_on(expected).tolist(),key=lambda i:(-lookup[i],i))[:128]
  chosen=[i for i in front if i not in expanded][:64]
  if not chosen:break
  expanded.update(chosen);demand=set(map(int,np.asarray(inv[np.asarray(graph[chosen])].ravel()//3)))-read
 else:raise AssertionError('nontermination')
 assert index==len(ws) and front[:10]==r['ids'] and len(read)==r['pages']
 return dict(query=r['query'],k=r['k'],pages=len(read),rounds=index,top10_equal=True,full_navigation=True)
rows=[json.loads(l) for l in (P/'native/runs.jsonl').open()];targets=[r for r in rows if r['query'] in [80,86] and r['profile'] and r['tile']==0]
tr=collections.defaultdict(list)
for l in (P/'native/traces.jsonl').open():
 w=json.loads(l)
 if w['query'] in [80,86] and w['tile']==0:tr[w['query'],w['k']].append(w)
result=[replay(r,tr[r['query'],r['k']]) for r in targets]
r=targets[0];ws=copy.deepcopy(tr[r['query'],r['k']]);ws[0]['pages'][0]=3333333
try:replay(r,ws)
except (AssertionError,KeyError):pass
else:raise AssertionError('invalid page accepted')
(P/'navigation_audit.json').write_text(json.dumps(dict(cases=result,negative_tests=1),indent=2));print('CPU NAVIGATION PASS',len(result))
# All 40 queries, all k and tile choices must have identical paths across IO models.
def signature(folder):
 import hashlib
 rows={}
 for line in (P/folder/'traces.jsonl').open():
  w=json.loads(line);key=(w['query'],w['k'],w['tile'],w['round']);rows[key]=hashlib.sha256(json.dumps([w['ndemand'],w['chosen'],w['pages']]).encode()).hexdigest()
 answers={}
 for line in (P/folder/'runs.jsonl').open():
  r=json.loads(line)
  if r['profile']:answers[r['query'],r['k'],r['tile']]=[r[f] for f in ['ids','pages','demand_pages','rounds','steps']]
 return rows,answers
base=signature('native')
for folder in ['ideal20','banks20']:assert signature(folder)==base,folder
(P/'cross_mode_audit.json').write_text(json.dumps(dict(full_paths_equal=True,answers_counts_equal=True,query_configs=len(base[1]),waves=len(base[0])),indent=2));print('CROSS MODE PASS')
