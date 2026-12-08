import os,json,collections,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
N=10_000_000;D=200;S=3
OLD=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
QROOT=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
base=np.memmap('/dev/shm/hbf_gemm25m_base.f32',dtype='f4',mode='r',shape=(25_000_000,D))[:N]
graph=np.memmap(OLD/'graph.u32',dtype='u4',mode='r',shape=(N,64))
order=np.memmap(OLD/'order.u32',dtype='u4',mode='r',shape=(N,))
inv=np.memmap(OLD/'inverse.u32',dtype='u4',mode='r',shape=(N,))
rng=np.random.default_rng(20261203)
def members(p):return np.asarray(order[p*S:min(N,(p+1)*S)],dtype='i8')
relcache={}
def related(p):
 if p not in relcache:
  edges=np.asarray(graph[members(p)]).ravel();pg=np.asarray(inv[edges],dtype='i8')//S
  unique,cnt=np.unique(pg,return_counts=True);mask=unique!=p;unique,cnt=unique[mask],cnt[mask]
  ix=np.lexsort((unique,-cnt));relcache[p]=unique[ix][:32].tolist()
 return relcache[p]
def search(q,extra,mode,L=128,width=1):
 cand={};expanded=set();seenpages=set();rounds=[];added=0
 def consume(pg):
  nonlocal added
  vv=np.concatenate([members(p) for p in pg]);ss=np.asarray(base[vv])@q
  for v,s in zip(vv,ss):cand[int(v)]=float(s)
  added+=len(vv)
 def trim():
  nonlocal cand
  cand=dict(sorted(cand.items(),key=lambda z:(-z[1],z[0]))[:L])
 initial=sorted(set(int(inv[x])//S for x in [0,N//4,N//2,3*N//4]));consume(initial);seenpages.update(initial);rounds.append(initial);trim()
 while len(rounds)<512:
  todo=[v for v in cand if v not in expanded]
  if not todo:break
  chosen=sorted(todo,key=lambda z:(-cand[z],z))[:width];expanded.update(chosen)
  demand=sorted(set(int(x)//S for x in inv[np.asarray(graph[chosen]).ravel()])-seenpages)
  pg=list(demand)
  if extra and demand:
   if mode=='edge':
    # offline graph-only page directory, no query/future trace in ranking
    votes=collections.Counter()
    for p in demand:
     for rank,r in enumerate(related(p)):votes[r]+=1/(rank+1)
    candidates=sorted(votes,key=lambda r:(-votes[r],r))
   else:
    candidates=rng.integers(0,(N+S-1)//S,size=extra*2).tolist()
   pg+= [p for p in candidates if p not in seenpages and p not in pg][:extra]
  if pg:
   consume(pg);seenpages.update(pg);rounds.append(pg);trim()
 ids=sorted(cand,key=lambda v:(-cand[v],v))[:10]
 return dict(ids=ids,round_pages=[len(x) for x in rounds],pages=len(seenpages),rounds=len(rounds),scored=added,expanded=len(expanded),capped=len(rounds)>=512)
queries=np.load(QROOT/'test.npy')[:32];gt=np.load(QROOT/'gt.npz')['ids'][512:544]
rows=[]
for mode,extra,L,width in [('edge',0,256,1),('edge',64,256,1),('edge',0,128,4),('edge',0,256,4),('edge',0,256,16)]:
 for qi,q in enumerate(queries):
  r=search(q,extra,mode,L,width);r.update(mode=mode,extra=extra,L=L,width=width,query=qi,recall=len(set(r['ids'])&set(map(int,gt[qi])))/10);rows.append(r)
 (P/'controls.json').write_text(json.dumps(rows));print('SEARCH',mode,extra,L,width,'recall',np.mean([x['recall'] for x in rows if x['mode']==mode and x['extra']==extra]),flush=True)
