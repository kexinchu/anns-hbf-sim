import json,collections,sys,copy
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;root=Path('/home/kec23008/hbf-blockgraph-2026-11-24');N=10000000
order=np.memmap(root/'order.u32',np.uint32,mode='r',shape=(N,));inv=np.memmap(root/'inverse.u32',np.uint32,mode='r',shape=(N,));graph=np.memmap(root/'graph.u32',np.uint32,mode='r',shape=(N,64));x=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,mode='r',shape=(25000000,200));qs=np.fromfile(p/'queries.f32',np.float32).reshape(-1,200)
def ids_on(ps):return np.asarray([int(order[v*3+j]) for v in ps for j in range(3) if v*3+j<N],np.int64)
def score(ids,q):
 xx=np.asarray(x[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=xx[:,b:b+n]*q[b:b+n]
 for o in (16,8,4,2,1):v[:,:32-o]=v[:,:32-o]+v[:,o:]
 return v[:,0]
dirs={}
def directory(page):
 if page not in dirs:
  dest=inv[np.asarray(graph[ids_on([page])]).ravel()]//3;dest=dest[dest!=page];u,c=np.unique(dest,return_counts=True);ix=np.lexsort((u,-c))[:32];dirs[page]=u[ix].tolist()
 return dirs[page]
def replay(r,ws):
 visible=set();expanded=set();attempted=set();front=[];chosen=[];required=set();roundno=-1;commits=0;demandcount=0;committed_count=0;spec_pages=set();used_spec_pages=set();used_spec_nodes=0
 for w in ws:
  assert w['query']==r['query'] and w['mode']==r['mode']
  if w['event'] in ('control','terminal'):
   assert not required,'navigation before mandatory commit'
   roundno+=1;assert w['round']==roundno
   if roundno==0:demand=set(int(inv[j*(N//4)]//3) for j in range(4))
   else:
    chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen)
    for i in chosen:
     page=int(inv[i]//3)
     if page in spec_pages:used_spec_pages.add(page);used_spec_nodes+=1
    demand=set(map(int,(inv[np.asarray(graph[chosen]).ravel()]//3).tolist()))-visible if chosen else set()
   if w['event']=='terminal':assert not chosen and roundno>0;continue
   assert w['nd']==len(demand) and set(w['pages'][:w['nd']])==demand,'wrong demand set'
   proposed=set()
   if r['mode'] and roundno>0 and chosen:
    anchors=set(map(int,(inv[np.asarray(graph[chosen[:1]]).ravel()]//3).tolist()))&demand
    for a in anchors:
     for v in directory(a):
      if v in visible or v in demand or (r['mode']>=2 and v in attempted):continue
      proposed.add(v);break
   assert set(w['pages'][w['nd']:])==proposed,('wrong prefetch proposals',r['query'],r['mode'],roundno,sorted(set(w['pages'][w['nd']:])-proposed)[:10],sorted(proposed-set(w['pages'][w['nd']:]))[:10])
   assert len(w['pages'])==len(demand|proposed)
   attempted.update(proposed);demandcount+=len(demand)
   required=demand|proposed if r['mode']==1 else demand
  elif w['event']=='commit':
   ps=w['pages'];nd=w['nd'];assert set(ps[:nd])==required and len(ps[:nd])==len(required),'mandatory commit mismatch'
   assert len(ps)==len(set(ps)) and not visible.intersection(ps),'duplicate page commit'
   if r['mode']<2:assert nd==len(ps),'unexpected speculative join'
   assert set(ps[nd:])<=attempted and not set(ps[nd:]).intersection(required),'illegal speculative join'
   spec_pages.update(ps[nd:]);required=set();commits+=1;committed_count+=len(ps);visible.update(ps)
   ids=ids_on(sorted(ps));ss=score(ids,qs[r['query']]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda z:(-z[0],z[1]))[:128]
  else:raise AssertionError('unknown event')
 assert ws[-1]['event']=='terminal' and not required
 assert [i for _,i in front[:10]]==r['ids'],'wrong top10'
 assert commits==r['rounds'] and demandcount==r['demand_pages']
 assert committed_count==r['mandatory_scored']+r['spec_committed']
 return dict(query=r['query'],mode=r['mode'],B=r['B'],commits=commits,committed_pages=committed_count,CPU_exact_top10_equal=True,speculative_committed_pages=len(spec_pages),speculative_pages_later_expanded=len(used_spec_pages),speculative_nodes_later_expanded=used_spec_nodes,top10_nodes_from_speculative_pages=sum(int(inv[i]//3) in spec_pages for _,i in front[:10]))
names=sys.argv[1:] or ['smoke'];result=[]
for name in names:
 rows=[json.loads(s) for s in (p/(name+'.jsonl')).open()];events=collections.defaultdict(list)
 for l in (p/(name+'-waves.jsonl')).open():
  w=json.loads(l);events[w['query'],w['mode']].append(w)
 for r in rows:
  # Every nonblocking execution is replayed, including timing-dependent paths.
  if r['mode']>=2 or name.startswith('smoke') or name.startswith('stress'):
   result.append(replay(r,events[r['query'],r['mode']]));print('PASS',name,r['query'],r['mode'],flush=True)
 if name.startswith('smoke'):
  for m in sorted({r['mode'] for r in rows if r['mode']>=2}):
   row=next(r for r in rows if r['mode']==m);bad=copy.deepcopy(events[row['query'],m]);next(w for w in bad if w['event']=='commit')['pages'][-1]=3333333
   try:replay(row,bad)
   except AssertionError:pass
   else:raise AssertionError('invalid commit accepted')
(p/('audit-'+ '-'.join(names)+'.json')).write_text(json.dumps(dict(cases=result,CPU_replay_pass=True),indent=2))
