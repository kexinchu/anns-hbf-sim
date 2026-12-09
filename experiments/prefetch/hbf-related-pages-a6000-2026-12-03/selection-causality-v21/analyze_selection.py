"""CPU-only causal feature reconstruction. Labels are constructed separately."""
import json,sys,collections,importlib.util,bisect,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; SRC=Path('/dev/shm/hbf-pressure-normal-first-v20-20261207')
spec=importlib.util.spec_from_file_location('resource',SRC/'resource_audit.py');ra=importlib.util.module_from_spec(spec);spec.loader.exec_module(ra)
N=10000000; ROOT=Path('/home/kec23008/hbf-blockgraph-2026-11-24')
order=np.memmap(ROOT/'order.u32',np.uint32,'r',shape=(N,));inv=np.memmap(ROOT/'inverse.u32',np.uint32,'r',shape=(N,));graph=np.memmap(ROOT/'graph.u32',np.uint32,'r',shape=(N,64));vectors=np.memmap('/dev/shm/hbf_gemm25m_base.f32',np.float32,'r',shape=(25000000,200));queries=np.fromfile(SRC/'queries.f32',np.float32).reshape(-1,200)
def rows(p):
 with p.open() as f:
  for l in f:yield json.loads(l)
def ids_on(pages):return np.array([int(order[p*3+j]) for p in pages for j in range(3) if p*3+j<N],dtype=np.int64)
def score(ids,q):
 x=np.asarray(vectors[ids]);v=np.zeros((len(ids),32),np.float32)
 for b in range(0,200,32):
  n=min(32,200-b);v[:,:n]+=x[:,b:b+n]*q[b:b+n]
 for o in (16,8,4,2,1):v[:,:32-o]=v[:,:32-o]+v[:,o:]
 return v[:,0]
def top(items):return sorted(items,key=lambda z:(-z[0],z[1]))[:128]
def neigh(ids):return set(map(int,(inv[np.asarray(graph[ids]).ravel()]//3))) if len(ids) else set()
def rankings(parents,excluded):
 # Input only causal ranked parents and historical state, never future labels.
 stats={}
 for rank,node in enumerate(parents):
  for p in neigh([node])-excluded:
   if p not in stats:stats[p]=[rank,0]
   stats[p][1]+=1
 return stats,dict(id_asc=sorted(stats),parent_rank=sorted(stats,key=lambda p:(stats[p][0],-stats[p][1],p)),support=sorted(stats,key=lambda p:(-stats[p][1],stats[p][0],p)),id_desc=sorted(stats,reverse=True))
def ledger_state(file,ws,q0):
 batch_sizes={(w['query']-q0,w['t_ps']):len(w['pages']) for w in ws if w['event']=='score_batch'}
 active=collections.defaultdict(set);done=collections.Counter();states={};accepted=collections.defaultdict(list)
 for z in rows(file):
  s,t,p,e=z['slot'],z['t_ps'],z['page'],z['event'];key=(s,t)
  if e=='score_done':
   done[key]+=1
   if done[key]==batch_sizes[key]:states[key]=set(active[s])
  elif e=='fresh_propose':active[s].add(p);accepted[key].append(p)
  elif e in ('promote','cancel','discard'):active[s].discard(p)
  elif e=='query_done':active[s].clear()
  assert len(active[s])<=64
 return states,accepted

def features(ws,result,states,accepted,q0):
 # This function never receives gate labels, future requests or ready timestamps.
 front=[];expanded=set();visible=set();attempted=set();scored_nodes=set();broad=set();required=set();prefix=[];wavebest=None;snapshots=collections.defaultdict(list);snap=None
 for w in ws:
  ev=w['event'];rnd=w['round'];t=w['t_ps']
  if ev in ('control','terminal'):
   assert not required
   if rnd==0:demand={int(inv[j*(N//4)]//3) for j in range(4)}
   else:
    chosen=[i for _,i in front if i not in expanded][:64];expanded.update(chosen);demand=neigh(chosen)-visible
   if ev=='terminal':assert not chosen;continue
   assert demand==set(w['pages'][:w['nd']]) and len(demand)==w['nd']
   required=demand;prefix=[];wavebest=None;batch_pages=set()
  elif ev=='score_batch':
   assert set(w['pages'])<=required and not batch_pages.intersection(w['pages']);batch_pages.update(w['pages'])
   ids=ids_on(w['pages']);scores=score(ids,queries[w['query']]);items=list(zip(map(float,scores),map(int,ids)));prefix.extend(items);scored_nodes.update(map(int,ids));broad.update(neigh(ids))
   best=top(items)[0]
   better=lambda a,b:b is None or (a[0],-a[1])>(b[0],-b[1])
   fire=better(best,wavebest) and (len(front)<10 or better(best,front[9]))
   if better(best,wavebest):wavebest=best
   excluded=visible|required|attempted;raw=neigh([best[1]]) if fire else set();current=raw-excluded
   assert w['nd']==(best[1] if current else -1)
   virtual=top(front+prefix);parents=[i for _,i in virtual if i not in expanded];assert set(parents)<=scored_nodes
   active=states[w['query']-q0,t];free=64-len(active)
   assert not current.intersection(active)
   assert sorted(current)[:free]==accepted[w['query']-q0,t],('admission mismatch',w['query'],t)
   stat,ranks=rankings(parents[:64],excluded|active)
   f64raw=neigh(parents[:64]);f128raw=neigh(parents)
   snap=dict(time=t,source=w['nd'],active=set(active),free=free,attempted=set(attempted),seen=visible|required,current=current,current_raw=raw,f64raw=f64raw,f64=set(stat),f128raw=f128raw,f128=f128raw-excluded-active,broad=set(broad),rankings={k:v[:64] for k,v in ranks.items()},source_rankings=dict(id_asc=sorted(current)[:64],id_desc=sorted(current,reverse=True)[:64]),parent_ids=parents[:64],parent_count=len(parents),score_nodes=len(ids),accepted=set(accepted[w['query']-q0,t]))
   snapshots[rnd].append(snap)
  elif ev=='fresh_signal':
   assert snap['time']==t and snap['source']==w['nd'] and snap['current']==set(w['pages']);attempted.update(w['pages'])
  elif ev=='commit':
   assert batch_pages==required==set(w['pages']);visible.update(required);required=set();front=top(front+prefix)
  else:raise AssertionError(ev)
 assert [i for _,i in front[:10]]==result['ids']
 return snapshots

def labels(a):
 # Future timestamps are used ONLY here, downstream of feature generation.
 ends=[g['end'] for g in a['gpu_intervals']];req={(r['slot'],r['page']):r for r in a['requests'] if 'score_start' in r};waves={(w['slot'],w['wave']):w for w in a['waves']};out=[]
 for j in a['jobs']:
  idx=bisect.bisect_right(ends,j['start'])-1;idle=ends[idx] if idx>=0 else 0
  if not(j['normal_threshold'] and j['release_after_idle'] and j['start']-idle>1):continue
  w=waves[j['slot'],j['wave']];remaining=[req[j['slot'],p] for p in w['pages'] if req[j['slot'],p]['score_start']>idle]
  ready=[r for r in remaining if r['ready']<=idle];blocked={r['page'] for r in remaining if r['ready']>idle};deficit=min(1024,len(remaining))-len(ready)
  assert deficit>0
  out.append(dict(slot=j['slot'],wave=j['wave'],time=j['start'],idle_start=idle,idle_ps=j['start']-idle,release=set(j['readiness_release_pages']),blocked=blocked,deficit=deficit,demand_time=w['start'],promoted={z['page'] for z in w['promotions']},remaining=len(remaining)))
 return out

def evaluate(g,s):
 rel=g['release'];blocked=g['blocked'];free=s['free'];d={}
 for name in ('current_raw','current','f64raw','f64','f128raw','f128','broad'):
  d[name]=dict(size=len(s[name]),release_hits=len(rel&s[name]),blocked_hits=len(blocked&s[name]))
 d['filters']=dict(seen=len(rel&s['seen']),attempted=len(rel&s['attempted']),active=len(rel&s['active']))
 d['ranks']={}
 for name,slate in s['rankings'].items():
  for cap in (64,free):
   key=name+('_64' if cap==64 else '_free');sel=set(slate[:cap]);hits=len(sel&blocked)
   d['ranks'][key]=dict(release_hits=len(sel&rel),blocked_hits=hits,deficit_covered=hits>=g['deficit'],slate_size=len(sel))
  if free==64:d['ranks'][name+'_free']=d['ranks'][name+'_64']
 d['source_ranks']={k:len(rel&set(v[:free])) for k,v in s['source_rankings'].items()}
 d.update(time=s['time'],free=free,source=s['source'],demand_lead_us=(g['demand_time']-s['time'])/1e6,gate_lead_us=(g['time']-s['time'])/1e6,parent_count=s['parent_count'],parents=s['parent_ids'],slates=s['rankings'])
 return d

def run(B,rep):
 name=f'full-b{B}-r{rep}-p0';allws=list(rows(SRC/(name+'-waves.jsonl')));results={(r['query'],r['mode']):r for r in rows(SRC/(name+'.jsonl'))};out=[];queries_out=[];inventory=[]
 for q0 in range(144,176,B):
  for mode in (8,10):
   ws=[w for w in allws if w['mode']==mode and q0<=w['query']<q0+B];states,accepted=ledger_state(SRC/f'{name}-ledger-b{B}-q{q0}-m{mode}.jsonl',ws,q0)
   fs={}
   for q in range(q0,q0+B):
    fs[q]=features([w for w in ws if w['query']==q],results[q,mode],states,accepted,q0)
    inventory.extend(dict(B=B,rep=rep,mode=mode,query=q,round=r,time=s['time'],free=s['free'],source=s['source'],current=len(s['current']),f64=len(s['f64']),f128=len(s['f128']),parents=s['parent_count']) for r,ss in fs[q].items() for s in ss)
   a=ra.analyze(B,rep,mode,0,q0);gates=labels(a)
   for q in range(q0,q0+B):queries_out.append(dict(B=B,rep=rep,mode=mode,query=q,exact_top10=True,latency_ps=results[q,mode]['latency_ps'],recall=results[q,mode]['recall'],exposed_ps=a['queries'][q-q0]['parts_ps'].get('exposed_data_wait',0),gates=sum(g['slot']==q-q0 for g in gates)))
   for g in gates:
    q=q0+g['slot'];prev=fs[q].get(g['wave']-1,[]) # score_batch round equals resource wave; control round is one less
    obj={k:(sorted(v) if isinstance(v,set) else v) for k,v in g.items()};obj.update(B=B,rep=rep,mode=mode,query=q,views={})
    if prev:
     views=dict(first=prev[0],last=prev[-1]);nonempty=[s for s in prev if s['current']]
     if nonempty:views['first_signal']=nonempty[0]
     obj['views']={k:evaluate(g,s) for k,s in views.items()}
     obj['union']={k:len(g['release']&set().union(*(s[k] for s in prev))) for k in ('current_raw','current','f64raw','f64','f128raw','f128','broad')}
     obj['union_accepted']=len(g['release']&set().union(*(s['accepted'] for s in prev)))
     obj['earliest_coverage_us']={k:max(((g['demand_time']-s['time'])/1e6 for s in prev if g['release']&s[k]),default=None) for k in ('current','f64','f128','broad')}
    else:assert g['wave']==1
    out.append(obj)
   print('PASS',B,rep,q0,mode,'gates',len(gates),flush=True)
 (P/f'analysis-b{B}-r{rep}.json').write_text(json.dumps(dict(queries=queries_out,gates=out,inventory=inventory)))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
