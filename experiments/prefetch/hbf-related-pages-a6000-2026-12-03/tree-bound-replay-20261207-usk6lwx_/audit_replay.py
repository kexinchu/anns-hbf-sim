import json,collections,sys
from pathlib import Path
p=Path(__file__).resolve().parent;src=Path('/dev/shm/hbf-fused-top8-v23-20261207')
def rows(f):
 with open(f) as h:
  for l in h:yield json.loads(l)
def audit(prefix):
 results=list(rows(p/(prefix+'.jsonl')));B=results[0]['B'];reference={d['query']:d for d in rows(src/f'full-b{B}-r0.jsonl') if d['mode']==0};checkpoints=collections.defaultdict(list)
 for c in rows(p/f'checkpoints-b{B}.jsonl'):checkpoints[c['query']].append(c)
 controls={}
 for w in rows(p/(prefix+'-waves.jsonl')):
  if w['event']=='control':controls[w['mode'],w['query'],w['t_ps']]=set(w['pages'])
 for r in results:
  old=reference[r['query']]
  for k in ['ids','wave_hashes','demand_pages','rounds','recall']:assert r[k]==old[k],(r['query'],r['mode'],k)
  assert r['peak_speculative']<=64;assert r['host_notify_ps']==r['signal_cost_ps']==0
 checks=[]
 for file in sorted(p.glob(prefix+'-ledger-*.jsonl')):
  q0=int(file.name.split('-q')[1].split('-')[0]);mode=int(file.stem.rsplit('-m',1)[1]);req={};frames=credit=hbm=0;active=[set() for _ in range(B)];scored=[set() for _ in range(B)];known=[set() for _ in range(B)];ideal=[set() for _ in range(B)];attempted=[set() for _ in range(B)];wave=[0]*B;cpidx=[0]*B;expected=[[] for _ in range(B)];physical=instant=0;busy=False;done=set()
  for e in rows(file):
   ev=e['event'];s=e['slot'];i=e['id'];page=e['page'];v=e['value'];t=e['t_ps']
   if ev in ['gpu_batch_start','control_batch_start']:assert not busy;busy=True
   elif ev in ['gpu_batch_done','control_batch_done']:assert busy;busy=False
   elif ev=='wave_known':wave[s]=page;known[s].update(controls[mode,q0+s,t])
   elif ev=='checkpoint':
    assert not expected[s];c=checkpoints[q0+s][cpidx[s]];cpidx[s]+=1;assert i==cpidx[s] and c['wave']==wave[s];assert set(c['prerequisites'])<=scored[s]
    if mode==14:ideal[s].update(set(c['pages'])-known[s])
    elif mode==13:
     eligible=[x for x in c['pages'] if x not in known[s] and x not in attempted[s]][:64];expected[s]=eligible;attempted[s].update(eligible)
    else:raise AssertionError('checkpoint in wrong scenario')
   elif ev=='fresh_propose':
    assert mode==13 and expected[s] and expected[s].pop(0)==page;assert len(active[s])<64;active[s].add(page);known[s].add(page)
   elif ev=='reject':assert mode==13 and expected[s] and expected[s].pop(0)==page and len(active[s])==64
   elif ev=='read_issue':
    assert i not in req;req[i]={'state':1,'slot':s,'page':page};frames+=1;credit+=1;physical+=1
   elif ev=='ideal_ready':
    assert mode==15 or (mode==14 and page in ideal[s]);assert i not in req;req[i]={'state':3,'slot':s,'page':page};frames+=1;instant+=1
   elif ev=='read_done':assert req[i]['state']==1;req[i]['state']=2;credit-=1;hbm+=1
   elif ev=='frame_ready':assert req[i]['state']==2;req[i]['state']=3;hbm-=1
   elif ev=='score_start':assert req[i]['state']==3;req[i]['state']=4;req[i]['end']=t+v
   elif ev=='score_done':
    assert req[i]['state']==4 and req[i]['end']==t;req[i]['state']=5;frames-=1;assert page not in scored[s];scored[s].add(page)
   elif ev=='commit':assert req[i]['state']==5;req[i]['state']=6
   elif ev=='promote':active[s].discard(page)
   elif ev=='cancel':active[s].discard(page)
   elif ev=='discard':assert req[i]['state']==3;req[i]['state']=7;frames-=1;active[s].discard(page)
   elif ev=='query_done':done.add(s)
   assert 0<=frames<=8192 and credit>=0 and hbm>=0
  assert not busy and frames==credit==hbm==0;assert len(done)==B;assert all(not z for z in active+expected)
  subset=[r for r in results if r['mode']==mode and q0<=r['query']<q0+B];assert len(subset)==B
  assert sum(r['pages'] for r in subset)==physical;assert sum(r['ideal_hits'] for r in subset)==instant
  for s in range(B):
   assert len(scored[s])==subset[s]['demand_pages']
   if mode in [13,14]:assert cpidx[s]==len(checkpoints[q0+s])
  checks.append({'file':file.name,'queries':B,'physical_reads':physical,'ideal_supplies':instant})
 assert sum(c['queries'] for c in checks)==len(results),'missing ledger coverage'
 out={'prefix':prefix,'matched_queries':len(results),'mean_recall':sum(r['recall'] for r in results)/len(results),'ledger_checks':checks,'path_answer_quality_equal':True,'causal_checkpoints_verified':True,'frame_byte_lifecycle_verified':True};(p/(prefix+'-AUDIT.json')).write_text(json.dumps(out,indent=2));print('PASS',prefix,len(results),len(checks),flush=True)
for name in sys.argv[1:]:audit(name)
