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
 batch_scored=set();wavebest=None;pending_source=None;signal_count=0;nonempty_signals=0;deferred_ranks=[];proposal_waves=0;proposals_total=0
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
   if 0<r['mode']<6 and roundno>0 and chosen and r['mode']!=5 and (r['mode']!=4 or chosen[0] in [i for _,i in front[:10]]):
    anchors=set(map(int,(inv[np.asarray(graph[chosen[:1]]).ravel()]//3).tolist()))&demand
    for a in anchors:
     for v in directory(a):
      if v in visible or v in demand or (r['mode']>=2 and v in attempted):continue
      proposed.add(v);break
   if r['mode']==5 and roundno>0 and chosen:
    deferred=[i for _,i in front if i not in expanded][:1]
    if deferred:
     deferred_ranks.append(next(j+1 for j,(_,i) in enumerate(front) if i==deferred[0]))
     proposed=set(map(int,(inv[np.asarray(graph[deferred]).ravel()]//3).tolist()))-visible-demand-attempted
   assert set(w['pages'][w['nd']:])==proposed,('wrong prefetch proposals',r['query'],r['mode'],roundno,sorted(set(w['pages'][w['nd']:])-proposed)[:10],sorted(proposed-set(w['pages'][w['nd']:]))[:10])
   assert len(w['pages'])==len(demand|proposed)
   proposal_waves+=bool(proposed);proposals_total+=len(proposed)
   attempted.update(proposed);demandcount+=len(demand)
   batch_scored=set();wavebest=None;prefix=front.copy()
   required=demand|proposed if r['mode']==1 else demand
  elif w['event']=='score_batch':
   assert r['mode']>=6 and set(w['pages'])<=required and not batch_scored.intersection(w['pages'])
   batch_scored.update(w['pages']);ids=ids_on(w['pages']);ss=score(ids,qs[r['query']]);last_ids=ids;last_scores=ss
   best=sorted(zip(map(float,ss),map(int,ids)),key=lambda z:(-z[0],z[1]))[0]
   def better(a,b):return b is None or (a[0],-a[1])>(b[0],-b[1])
   fire=better(best,wavebest) and (len(front)<10 or better(best,front[9]))
   if better(best,wavebest):wavebest=best
   pending_source=best[1] if fire else -1
   reported_source=w['nd']
   if r['mode'] not in (8,10,12):assert reported_source==pending_source,('source mismatch',reported_source,pending_source)
  elif w['event']=='fresh_signal':
   assert r['mode']>=6 and pending_source is not None and w['nd']==reported_source
   if r['mode']==12:
    # prefix contains only completed mandatory scores and the committed frontier.
    prefix=sorted(prefix+list(zip(map(float,last_scores),map(int,last_ids))),key=lambda z:(-z[0],z[1]))[:256]
    top=[i for _,i in prefix if i not in expanded][:8];fresh=set(map(int,last_ids));sources=[i if i in fresh else None for i in top]
    proposed=set()
    for j in range(64):
     for source in sources:
      if source is None:continue
      page=int(inv[int(graph[source,j])]//3)
      if page in visible or page in required or page in attempted or page in proposed:continue
      if len(proposed)<64:proposed.add(page)
    expected_source=next((i for i in sources if i is not None),-1) if proposed else -1
   else:
    proposed=set(map(int,inv[np.asarray(graph[pending_source])]//3))-visible-required-attempted if pending_source>=0 else set()
    expected_source=pending_source if (r['mode'] not in (8,10) or proposed) else -1
   assert w['nd']==expected_source,('source mismatch',w['nd'],expected_source)
   assert set(w['pages'])==proposed,('fresh proposal mismatch',r['query'],roundno)
   attempted.update(proposed);proposals_total+=len(proposed);signal_count+=1;nonempty_signals+=bool(proposed);pending_source=None
  elif w['event']=='commit':
   ps=w['pages'];nd=w['nd'];
   if r['mode']>=6:assert batch_scored==required and nd==len(ps)
   assert set(ps[:nd])==required and len(ps[:nd])==len(required),'mandatory commit mismatch'
   assert len(ps)==len(set(ps)) and not visible.intersection(ps),'duplicate page commit'
   if r['mode']<2:assert nd==len(ps),'unexpected speculative join'
   assert set(ps[nd:])<=attempted and not set(ps[nd:]).intersection(required),'illegal speculative join'
   spec_pages.update(ps[nd:]);required=set();commits+=1;committed_count+=len(ps);visible.update(ps)
   ids=ids_on(sorted(ps));ss=score(ids,qs[r['query']]);front=sorted(front+list(zip(map(float,ss),map(int,ids))),key=lambda z:(-z[0],z[1]))[:256]
  else:raise AssertionError('unknown event')
 assert ws[-1]['event']=='terminal' and not required
 assert [i for _,i in front[:10]]==r['ids'],'wrong top10'
 assert proposals_total==r['proposed']
 if r['mode']>=6:
  assert r['signals']==signal_count
  assert r['notifications']==(nonempty_signals if r['mode'] in (8,10,12) else signal_count)
 assert commits==r['rounds'] and demandcount==r['demand_pages']
 assert committed_count==r['mandatory_scored']+r['spec_committed']
 return dict(proposal_waves=proposal_waves,proposals_total=proposals_total,deferred_parent_front_ranks=deferred_ranks,query=r['query'],mode=r['mode'],B=r['B'],commits=commits,committed_pages=committed_count,CPU_exact_top10_equal=True,speculative_committed_pages=len(spec_pages),speculative_pages_later_expanded=len(used_spec_pages),speculative_nodes_later_expanded=used_spec_nodes,top10_nodes_from_speculative_pages=sum(int(inv[i]//3) in spec_pages for _,i in front[:10]))
names=sys.argv[1:] or ['smoke'];result=[]
# Independent completed run files can be replayed concurrently after GPU timing.
# Each subprocess executes the identical single-file verifier above.
if len(names)>1:
 import concurrent.futures,subprocess
 def verify_one(name):
  with (p/(name+'-cpu-replay.log')).open('w') as log:
   subprocess.run([sys.executable,__file__,name],stdout=log,stderr=subprocess.STDOUT,check=True)
  obj=json.loads((p/('audit-'+name+'.json')).read_text());assert obj['CPU_replay_pass']
  print('PASS_FILE',name,len(obj['cases']),flush=True);return obj['cases']
 with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,len(names))) as pool:
  for cases in pool.map(verify_one,names):result.extend(cases)
 (p/('audit-'+ '-'.join(names)+'.json')).write_text(json.dumps(dict(cases=result,CPU_replay_pass=True),indent=2))
 raise SystemExit(0)

for name in names:
 rows=[json.loads(s) for s in (p/(name+'.jsonl')).open()];events=collections.defaultdict(list)
 for l in (p/(name+'-waves.jsonl')).open():
  w=json.loads(l);events[w['query'],w['mode']].append(w)
 for r in rows:
  # Every nonblocking execution is replayed, including timing-dependent paths.
  if r['mode']>=0 or name.startswith('smoke') or name.startswith('stress'):
   result.append(replay(r,events[r['query'],r['mode']]));print('PASS',name,r['query'],r['mode'],flush=True)
 for rr in rows:
  if rr['mode']>=6:
   baseline=next((z for z in rows if z['query']==rr['query'] and z['mode']==0),None)
   if baseline:
    for key in ('ids','wave_hashes','demand_pages','rounds','mandatory_scored','recall'):assert rr[key]==baseline[key],('semantic drift',key)
   assert rr['spec_scored']==rr['spec_committed']==0
   assert rr['pages']==rr['mandatory_scored']+rr['discarded']
 if name.startswith('smoke'):
  for m in sorted({r['mode'] for r in rows if r['mode']>=2}):
   row=next(r for r in rows if r['mode']==m);bad=copy.deepcopy(events[row['query'],m]);next(w for w in bad if w['event']=='commit')['pages'][-1]=3333333
   try:replay(row,bad)
   except AssertionError:pass
   else:raise AssertionError('invalid commit accepted')
 # Negative tests exercise both forbidden source information and illegal successor proposals.
 if name.startswith('smoke'):
  for m in sorted({r["mode"] for r in rows if r["mode"]>=6}):
   row=next(r for r in rows if r['mode']==m)
   for mutation in ('source','proposal'):
    bad=copy.deepcopy(events[row['query'],m])
    if mutation=='source':
     event=next(w for w in bad if w['event']=='score_batch' and w['nd']>=0);event['nd']=10000000
    else:
     event=next(w for w in bad if w['event']=='fresh_signal');event['pages'].append(3333334)
    try:replay(row,bad)
    except (AssertionError,IndexError):pass
    else:raise AssertionError('illegal fresh signal accepted')
(p/('audit-'+ '-'.join(names)+'.json')).write_text(json.dumps(dict(cases=result,CPU_replay_pass=True),indent=2))
