import json,collections,re,sys
from pathlib import Path
p=Path(__file__).resolve().parent
names=sys.argv[1:] or ['smoke','stress-late','stress-frames','smoke-b8','full-b8-r0','full-b8-r1','full-b1-r0','full-b1-r1'];results=[]
if len(names)>1:
 import concurrent.futures,subprocess
 def verify_one(name):
  with (p/(name+'-events-replay.log')).open('w') as f:subprocess.run([sys.executable,__file__,name],stdout=f,stderr=subprocess.STDOUT,check=True)
  z=json.loads((p/('events-'+name+'.json')).read_text());print('PASS_FILE',name,len(z),flush=True);return z
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  for z in ex.map(verify_one,names):results.extend(z)
 (p/('events-'+'-'.join(names)+'.json')).write_text(json.dumps(results,indent=2))
 raise SystemExit(0)
for name in names:
 rows=[json.loads(x) for x in (p/(name+'.jsonl')).open()];bursts=[json.loads(x) for x in (p/(name+'-bursts.jsonl')).open()]
 for file in sorted(p.glob(name+'-ledger-*.jsonl')):
  B,q0,mode=map(int,re.search(r'-b(\d+)-q(\d+)-m(\d+)\.jsonl$',file.name).groups())
  proposal_time={};merge_time={};qd=collections.Counter();fair_count=0;burst=next(r["burst"] for r in rows if r["mode"]==mode and r["query"]==q0);cfg=next(b for b in bursts if b["mode"]==mode and b["burst"]==burst);phase={};choices=0;pressure_allowed=None;req={};by_page={};queued_promoted=set();remaining={};spec=collections.Counter();done={};merged={};gpu_busy=False;kind=None;credit=0;frames=0;peak=0;last=0;gputime=0;readtime=0;overlap=0;stages=collections.Counter();promotions=0;promotion_states=collections.Counter();early_merges=0;returns_inflight=0;discards=0;mixed_snapshots=0;mixed_pages=0
  for l in file.open():
   x=json.loads(l);t=x['t_ps'];ev=x['event'];s=x['slot'];i=x['id'];page=x['page'];assert t>=last
   dt=t-last;gputime+=dt*gpu_busy;readtime+=dt*(credit>0);overlap+=dt*(gpu_busy and credit>0)
   if gpu_busy:stages[kind]+=dt
   last=t
   if ev=='pressure_choice':
    assert frames==cfg['global_frames'] and credit==0 and not any(r['state']==2 for r in req.values())
    normal=partial=0;normal_slots=set();partial_slots=set()
    for slot in range(B):
     ready=sum(r['slot']==slot and r['state']==3 and r['required'] for r in req.values())
     if phase.get(slot)==2 and ready:
      if ready>=int(__import__('os').environ.get('TEST_BATCH',1024)) or ready==remaining[slot]:normal+=1;normal_slots.add(slot)
      else:partial+=1;partial_slots.add(slot)
    assert (page,i)==(normal,partial),('pressure snapshot',page,i,normal,partial)
    assert x['value']==bool(cfg['pressure_normal_first'] and normal)
    pressure_allowed=normal_slots if x['value'] else normal_slots|partial_slots
    choices+=1
   if ev=='wave_known':phase[s]=2
   elif ev in ('control_start','score_start','merge_start'):phase[s]=4
   elif ev=='score_done':phase[s]=2 if remaining[s]>1 else 3
   elif ev=='merge_done':phase[s]=1
   elif ev=='query_done':phase[s]=5
   if ev=='fair_grant':
    assert mode in (9,10,12) and qd[s]==0 and sum(qd.values())>0 and frames<cfg['global_frames']
    resident=sum(r['state'] in (1,2,3) and not r['required'] for r in req.values())
    assert x['value']==resident+1<=min(64*B,max(1,cfg['global_frames']//8));fair_count+=1
   elif ev=='fresh_propose':
    assert mode>=6 and (s,page) not in proposal_time;proposal_time[s,page]=t
   elif ev=='piggyback_snapshot':
    assert not gpu_busy and 0<page<=1024 and 0<x['value']<=64
    assert sum(r['slot']==s and r['state']==3 and not r['required'] for r in req.values())==x['value']
    mixed_snapshots+=1;mixed_pages+=x['value']
   elif ev in ('gpu_batch_start','control_batch_start'):
    assert not gpu_busy;gpu_busy=True;kind='control' if ev=='control_batch_start' else ('merge' if page==1 else ('spec_score' if page==2 else ('mixed_score' if page==3 else 'demand_score')))
   elif ev in ('gpu_batch_done','control_batch_done'):assert gpu_busy;gpu_busy=False;pressure_allowed=None
   elif ev=='wave_known':assert remaining.get(s,0)==0;remaining[s]=x['value'];merged[s]=False;qd[s]+=x['value']
   elif ev=='read_issue':
    assert s not in done and i not in req
    if (s,page) in by_page:assert mode>=6 and req[by_page[s,page]]['state']==7
    if x['value']:qd[s]-=1;assert qd[s]>=0
    elif mode in (6,8):assert sum(qd.values())==0
    elif mode in (9,10,12):assert qd[s]==0
    if mode>=6 and not x['value']:
     assert (s,page) in proposal_time and proposal_time[s,page]<=t
     if mode==7:assert merge_time.get(s,-1)>=proposal_time[s,page]
    req[i]=dict(slot=s,page=page,state=1,required=bool(x['value']));by_page[s,page]=i;credit+=1;frames+=1;peak=max(peak,frames)
    if (s,page) in queued_promoted:assert req[i]['required']
   elif ev=='promote':
    promotions+=1;promotion_states[str(x['value'])]+=1
    if x['value']>0:qd[s]-=1;assert qd[s]>=0
    if i==0:assert (s,page) not in by_page;queued_promoted.add((s,page))
    else:
     r=req[i];assert r['slot']==s and r['page']==page and 1<=r['state']<=3 and not r['required'];r['required']=True
   elif ev=='read_done':assert req[i]['state']==1;req[i]['state']=2;credit-=1
   elif ev=='frame_ready':assert req[i]['state']==2;req[i]['state']=3
   elif ev in ('score_start','spec_score_start'):
    assert pressure_allowed is None or s in pressure_allowed,'ineligible pressure job'
    r=req[i];assert gpu_busy and s not in done and r['state']==3 and r['required']==(ev=='score_start');r['state']=4
   elif ev in ('score_done','spec_score_done'):
    r=req[i];assert r['state']==4 and r['required']==(ev=='score_done');r['state']=5;frames-=1
    if ev=='score_done':remaining[s]-=1;assert remaining[s]>=0
    else:spec[s]+=1
   elif ev=='merge_start':
    merge_time[s]=t
    assert gpu_busy and remaining[s]==0 and x['value']==spec[s]
    if any(r['slot']==s and not r['required'] and r['state'] in (1,2,3) for r in req.values()):early_merges+=1
   elif ev=='commit':
    r=req[i];assert r['state']==5 and remaining[s]==0;r['state']=6
    if x['value']:assert not r['required'];spec[s]-=1
    else:assert r['required']
   elif ev=='merge_done':assert remaining[s]==0 and spec[s]==0;merged[s]=True
   elif ev=='control_start':assert gpu_busy and (s not in remaining or (remaining[s]==0 and merged[s] and spec[s]==0))
   elif ev=='cancel':assert i==0 and ((s,page) not in by_page or (mode>=6 and req[by_page[s,page]]['state']==7)) and (s,page) not in queued_promoted
   elif ev=='discard':
    r=req[i];assert r['state']==3 and not r['required'];r['state']=7;frames-=1;discards+=1
   elif ev=='query_done':
    assert s not in done and remaining[s]==0 and merged[s] and spec[s]==0;done[s]=t
    assert all(not r['required'] or r['state']==6 for r in req.values() if r['slot']==s)
    if any(r['slot']==s and r['state'] in (1,2) for r in req.values()):returns_inflight+=1
  assert sum(qd.values())==0
  assert fair_count==sum(r.get("fair_grants",0) for r in rows if r["mode"]==mode and r["burst"]==burst)
  assert len(done)==B and not gpu_busy and credit==frames==0 and all(r['state'] in (6,7) for r in req.values())
  b=next(r for r in bursts if r['mode']==mode and r['burst']==burst)
  assert (gputime,readtime,overlap,peak,len(req))==(b['GPU_busy_ps'],b['HBF_outstanding_ps'],b['overlap_ps'],b['peak_frames'],b['reads'])
  for r in [r for r in rows if r['mode']==mode and r['burst']==burst]:assert done[r['query']-q0]==r['latency_ps']
  if name=='stress-late' and mode>=6:
   assert promotion_states['1']+promotion_states['2']>0 or returns_inflight>0
   if returns_inflight:assert b['device_drain_ps']>b['batch_end_ps']
  if name=='stress-frames':assert b['pressure_flushes']>0
  results.append(dict(name=name,B=B,mode=mode,burst=burst,pressure_choices=choices,reads=len(req),peak_frames=peak,promotions=promotions,promotion_states=dict(promotion_states),merges_with_unscored_prefetch=early_merges,returns_with_inflight_prefetch=returns_inflight,discarded_reads=discards,resource_service_ps=dict(stages),mixed_snapshots=mixed_snapshots,mixed_pages=mixed_pages,causality_and_conservation_pass=True))
  print('PASS',name,mode,'promotions',promotions,'early_merges',early_merges,'return_inflight',returns_inflight,flush=True)
(p/('events-'+ '-'.join(names)+'.json')).write_text(json.dumps(results,indent=2))
