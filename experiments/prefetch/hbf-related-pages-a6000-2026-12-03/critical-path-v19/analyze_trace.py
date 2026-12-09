from pathlib import Path
import json,collections,itertools,hashlib
P=Path(__file__).resolve().parent;SRC=P.parent/'fused-notify-v18';MODES=(0,8,10)
def rows(f):
 with f.open() as h:
  for l in h:yield json.loads(l)
def analyze(B,rep,mode):
 name=f'full-b{B}-r{rep}';f=SRC/f'{name}-ledger-b{B}-q144-m{mode}.jsonl'
 demand={}
 for x in rows(SRC/f'{name}-waves.jsonl'):
  if x['mode']==mode and 144<=x['query']<144+B and x['event']=='control' and x['nd']:
   demand[x['t_ps'],x['query']-144]=x['pages'][:x['nd']]
 qs=[dict(phase='control_wait',remaining=0,ready=set(),wave=0,eligible_since=None,job=None,parts=collections.Counter()) for _ in range(B)]
 req={};by={};waves={};jobs=[];gpu_intervals=[];busy=False;kind=None;gpu_start=0;frames=credit=hbm=0;pref_frames=0;last=0;full_pref_ps=full_ps=0;exposed=[];proposal={};stats=collections.Counter()
 def pressure():return frames==8192 and not credit and not hbm
 def eligible(q,exclude=False):
  n=len(q['ready']);n-=sum(req[i].get('ready_hit',False) for i in q['ready']) if exclude else 0
  return q['phase']=='demand' and n>0 and (n>=1024 or n==q['remaining'] or pressure())
 for t,gg in itertools.groupby(rows(f),lambda z:z['t_ps']):
  dt=t-last
  if frames==8192:
   full_ps+=dt
   if pref_frames:full_pref_ps+=dt
  for s,q in enumerate(qs):
   if q['phase']=='done':continue
   if q['phase'] in ('control','score','merge'):k='own_'+q['phase']
   elif busy:k='covered_data_wait' if q['phase']=='demand' and not eligible(q) else 'runnable_gpu_wait'
   elif q['phase']=='demand' and not eligible(q):k='exposed_data_wait'
   else:k='scheduler_gap'
   q['parts'][k]+=dt
   if dt and k=='exposed_data_wait':
    if exposed and exposed[-1]['slot']==s and exposed[-1]['end']==last and exposed[-1]['wave']==q['wave']:exposed[-1]['end']=t
    else:exposed.append(dict(slot=s,wave=q['wave'],start=last,end=t))
  for z in gg:
   ev=z['event'];s=z['slot'];i=z['id'];page=z['page'];v=z['value'];q=qs[s] if s>=0 else None
   if ev in ('control_batch_start','gpu_batch_start'):
    assert not busy;busy=True;gpu_start=t;kind='control' if ev=='control_batch_start' else ('merge' if page==1 else 'score');batch_pressure=pressure();batch_pref=pref_frames;batch_frames=frames
   elif ev in ('control_batch_done','gpu_batch_done'):
    assert busy;gpu_intervals.append(dict(start=gpu_start,end=t,kind=kind));busy=False
   elif ev=='control_start':q['phase']='control';q['eligible_since']=None
   elif ev=='control_done':q['phase']='control_wait'
   elif ev=='wave_known':
    q['wave']=page;q['remaining']=v;q['phase']='demand';q['eligible_since']=None;assert not q['ready']
    ps=demand[t,s];assert len(ps)==v
    waves[s,page]=dict(slot=s,wave=page,start=t,pages=ps,jobs=[],ready_hits=[],promotions=[])
   elif ev=='fresh_propose':proposal[s,page]=t
   elif ev=='promote':
    w=waves[s,q['wave']];w['promotions'].append(dict(page=page,state=v,time=t))
    if i:
     r=req[i];assert not r['required'];r['required']=True;pref_frames-=1;r['wave']=q['wave'];r['demand']=t;r['ready_hit']=v==3
     if v==3:q['ready'].add(i);w['ready_hits'].append(page)
   elif ev=='read_issue':
    req[i]=dict(slot=s,page=page,issue=t,required=bool(v),origin_pref=not v,state=1,ready_hit=False)
    r=req[i];by[s,page]=i;frames+=1;credit+=1
    if v:r['wave']=q['wave'];r['demand']=waves[s,q['wave']]['start']
    else:pref_frames+=1;r['proposal']=proposal[s,page]
   elif ev=='read_done':req[i]['hbf_done']=t;req[i]['state']=2;credit-=1;hbm+=1
   elif ev=='frame_ready':
    r=req[i];r['ready']=t;r['state']=3;hbm-=1
    if r['required']:qs[r['slot']]['ready'].add(i)
   elif ev=='score_start':
    r=req[i];assert i in q['ready']
    if q['job'] is None:
     n=len(q['ready']);nr=sum(req[k]['ready_hit'] for k in q['ready']);remaining=q['remaining'];normal=n>=min(1024,remaining)
     j=dict(slot=s,wave=q['wave'],start=t,end=t+v,pages=[],ready_count=n,ready_hit_count=nr,remaining=remaining,pressure=batch_pressure,pref_frames=batch_pref,frames=batch_frames,normal_threshold=normal,ready_hit_threshold_support=normal and n-nr<min(1024,remaining),eligible_since=q['eligible_since'],eligible_lag_ps=t-q['eligible_since'] if q['eligible_since'] is not None else None)
     jobs.append(j);q['job']=j;waves[s,q['wave']]['jobs'].append(len(jobs)-1);q['phase']='score';q['eligible_since']=None
    j=q['job'];assert j['start']==t and j['end']==t+v;j['pages'].append(page);q['ready'].remove(i);r['state']=4;r['score_start']=t;r['score_end']=t+v
   elif ev=='score_done':
    r=req[i];r['state']=5;frames-=1;q['remaining']-=1
    j=q['job'];j['done_n']=j.get('done_n',0)+1
    if j['done_n']==len(j['pages']):q['job']=None;q['phase']='demand' if q['remaining'] else 'merge_wait';q['eligible_since']=None
   elif ev=='merge_start':q['phase']='merge';waves[s,q['wave']]['merge_start']=t
   elif ev=='merge_done':q['phase']='control_wait';waves[s,q['wave']]['merge_end']=t
   elif ev=='commit':req[i]['state']=6
   elif ev=='discard':frames-=1;pref_frames-=1;req[i]['state']=7
   elif ev=='query_done':q['phase']='done';q['finish']=t
  for q in qs:
   if eligible(q):
    if q['eligible_since'] is None:q['eligible_since']=t
   elif q['phase']=='demand':q['eligible_since']=None
  assert 0<=frames<=8192 and pref_frames>=0 and credit>=0 and hbm>=0
  last=t
 assert frames==credit==hbm==pref_frames==0 and not busy
 source_rows=[x for x in rows(SRC/f'{name}.jsonl') if x['mode']==mode and x['burst']==0]
 for s,q in enumerate(qs):
  assert sum(q['parts'].values())==q['finish']==source_rows[s]['latency_ps']
  assert len([j for j in jobs if j['slot']==s])==source_rows[s]['signals'] or mode==0
 for w in waves.values():
  rs=[req[by[w['slot'],p]] for p in w['pages']];assert all(r['wave']==w['wave'] for r in rs)
  w['last_ready']=max(r['ready'] for r in rs);w['last_ready_pages']=[r['page'] for r in rs if r['ready']==w['last_ready']]
  w['last_ready_is_pref']=any(r['origin_pref'] for r in rs if r['ready']==w['last_ready'])
  w['first_score']=jobs[w['jobs'][0]]['start'];w['last_score_start']=jobs[w['jobs'][-1]]['start'];w['last_score_end']=max(jobs[k]['end'] for k in w['jobs'])
  w['expected_jobs']=(len(w['pages'])+1023)//1024;w['extra_jobs']=len(w['jobs'])-w['expected_jobs'];assert w['extra_jobs']>=0
 for j in jobs:
  j['short_nonterminal']=len(j['pages'])<1024 and len(j['pages'])<j['remaining']
  j['ready_hit_pages']=[p for p in j['pages'] if req[by[j['slot'],p]]['ready_hit']]
  j['readiness_release_pages']=[p for p in j['pages'] if req[by[j['slot'],p]]['ready']==j['eligible_since']]
  j['release_after_idle']=j['eligible_lag_ps']==1 and bool(j['readiness_release_pages'])
 cfg=next(z for z in rows(SRC/f'{name}-bursts.jsonl') if z['mode']==mode and z['burst']==0)
 assert sum(g['end']-g['start'] for g in gpu_intervals)==cfg['GPU_busy_ps']
 assert len(jobs)+len(waves)==cfg['gpu_jobs']
 assert sum(j['pressure'] for j in jobs)==cfg['pressure_flushes']
 for j in jobs:
  assert j['normal_threshold'] or j['pressure']
  assert not j['short_nonterminal'] or j['pressure']
  assert all(req[by[j['slot'],p]]['ready']<=j['start'] for p in j['pages'])
 for w in waves.values():
  assert sorted(p for n in w['jobs'] for p in jobs[n]['pages'])==sorted(w['pages'])
 perq=[dict(slot=s,query=144+s,finish_ps=q['finish'],parts_ps=dict(q['parts'])) for s,q in enumerate(qs)]
 return dict(B=B,rep=rep,mode=mode,file=f.name,queries=perq,waves=list(waves.values()),jobs=jobs,requests=list(req.values()),gpu_intervals=gpu_intervals,exposed_intervals=exposed,full_frames_ps=full_ps,full_frames_with_pref_ps=full_pref_ps)
allr=[]
for B in (1,8):
 for rep in (0,1):
  for mode in MODES:
   a=analyze(B,rep,mode);allr.append(a);(P/f'trace-b{B}-r{rep}-m{mode}.json').write_text(json.dumps(a,separators=(',',':')));print('PASS',B,rep,mode,flush=True)
summary=[]
for a in allr:
 js=a['jobs'];ws=a['waves'];B=a['B'];q=a['queries']
 d={k:a[k] for k in ('B','rep','mode','file','full_frames_ps','full_frames_with_pref_ps')}
 d.update(mean_response_us=sum(z['finish_ps'] for z in q)/B/1e6,parts_us={k:sum(z['parts_ps'].get(k,0) for z in q)/B/1e6 for k in set().union(*(z['parts_ps'] for z in q))},waves=len(ws),score_jobs=len(js),extra_score_jobs=sum(w['extra_jobs'] for w in ws),short_nonterminal_jobs=sum(j['short_nonterminal'] for j in js),ready_hits=sum(len(w['ready_hits']) for w in ws),ready_hit_threshold_support_jobs=sum(j['ready_hit_threshold_support'] for j in js),support_jobs_immediate=sum(j['ready_hit_threshold_support'] and j['eligible_lag_ps']==1 for j in js),support_gpu_wait_us=sum((j['eligible_lag_ps'] or 0)/1e6 for j in js if j['ready_hit_threshold_support']),last_ready_pref_waves=sum(w['last_ready_is_pref'] for w in ws),readiness_release_jobs=sum(j['release_after_idle'] for j in js),short_jobs_with_pref_frames=sum(j['short_nonterminal'] and j['pref_frames']>0 for j in js))
 summary.append(d)
(P/'summary.json').write_text(json.dumps(summary,indent=2))
# Match actual baseline release witnesses to pages prefetched by the fused variants.
comparisons=[]
for a in allr:
 if a['mode']==0:continue
 base=next(z for z in allr if (z['B'],z['rep'],z['mode'])==(a['B'],a['rep'],0))
 pref={(r['slot'],r['page']):r for r in a['requests'] if r['ready_hit']}
 hits=[]
 for j in base['jobs']:
  if not j['release_after_idle']:continue
  ps=[p for p in j['readiness_release_pages'] if (j['slot'],p) in pref]
  if ps:hits.append(dict(slot=j['slot'],wave=j['wave'],baseline_start=j['start'],baseline_release_pages=j['readiness_release_pages'],prefetched_release_pages=ps))
 comparisons.append(dict(B=a['B'],rep=a['rep'],mode=a['mode'],baseline_release_jobs=sum(j['release_after_idle'] for j in base['jobs']),matched_release_jobs=len(hits),matches=hits))
(P/'baseline-release-matches.json').write_text(json.dumps(comparisons,indent=2))
manifest=[]
for f in sorted(SRC.glob('full-*.jsonl')):
 if 'warm' in f.name:continue
 if '-ledger-' in f.name and not any(f.name.endswith(f'-m{m}.jsonl') for m in MODES):continue
 manifest.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
(P/'INPUT_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
