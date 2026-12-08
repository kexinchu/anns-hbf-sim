import json,collections,statistics,re
from pathlib import Path
p=Path(__file__).resolve().parent;src=p.parent
pages=[];waveout=[];gates=[];meta=[];proposal_requests=[]
for B in (1,8):
 for rep in (0,1):
  run=f'full-b{B}-r{rep}'
  for mode in (0,2,3):
   props=collections.defaultdict(set)
   for l in (src/(run+'-waves.jsonl')).open():
    w=json.loads(l)
    if w['mode']==mode and w['event']=='control' and 144<=w['query']<144+B:props[w['query']-144].update(w['pages'][w['nd']:])
   flags=collections.defaultdict(dict)
   file=src/f'{run}-ledger-b{B}-q144-m{mode}.jsonl';req={};wave={};jobs=collections.defaultdict(list);wave_req=collections.defaultdict(list);wave_meta=collections.defaultdict(dict);prev_gpu_end=0;start_prev={};ngates=0;gpu_idle=0;sample_pages=[]
   for l in file.open():
    x=json.loads(l);ev=x['event'];slot=x['slot'];pg=x['page'];t=x['t_ps'];key=(slot,pg)
    if ev in ('reject','cancel','promote'):flags[key][ev]=x['value'] if ev=='promote' else True
    if ev in ('control_batch_start','gpu_batch_start'):
     start_prev[t]=prev_gpu_end;gpu_idle+=max(0,t-prev_gpu_end)
    elif ev in ('control_batch_done','gpu_batch_done'):prev_gpu_end=t
    elif ev=='wave_known':wave[slot]=pg;wave_meta[slot,pg]['known']=t
    elif ev=='read_issue':req[key]=dict(page=pg,slot=slot,issue=t,issued_spec=not bool(x['value']))
    elif ev=='frame_ready':req[key]['ready']=t
    elif ev=='promote':
     if key in req:req[key]['promoted_state']=x['value']
    elif ev in ('score_start','spec_score_start'):
     r=req[key];r.update(score_start=t,score_wave=wave[slot],spec=ev=='spec_score_start');jobs[slot,t].append(key)
     if ev=='score_start':wave_req[slot,wave[slot]].append(key)
    elif ev in ('score_done','spec_score_done'):req[key]['score_done']=t
    elif ev=='commit':req[key].update(commit=t,commit_wave=wave[slot])
    elif ev=='merge_start':wave_meta[slot,wave[slot]]['merge_start']=t
    elif ev=='merge_done':wave_meta[slot,wave[slot]]['merge_done']=t
   for (slot,t),keys in jobs.items():
    mandatory=[req[k] for k in keys if not req[k]['spec']]
    if not mandatory:continue
    last_ready=max(r['ready'] for r in mandatory);last_gpu=start_prev[t]
    # An observed dispatch triggered immediately after HBM visibility while the shared GPU was idle.
    if t-last_ready<=2 and t-last_gpu>2:
     for r in mandatory:
      if r['ready']==last_ready:
       gates.append(dict(run=run,B=B,mode=mode,query=144+slot,page=r['page'],wave=r['score_wave'],idle_ps=t-last_gpu))
       ngates+=1
   for (slot,w),keys in wave_req.items():
    rr=[req[k] for k in keys];m=wave_meta[slot,w];last=max(r['ready'] for r in rr)
    waveout.append(dict(run=run,B=B,mode=mode,query=144+slot,wave=w,demand_pages=len(rr),last_ready=last,last_ready_pages=[r['page'] for r in rr if r['ready']==last],last_score_done=max(r['score_done'] for r in rr),**m))
   for r in req.values():
    if r.get('spec'):
     z=dict(run=run,B=B,mode=mode,query=144+r['slot'],page=r['page'],issue=r['issue'],ready=r['ready'],score_start=r['score_start'],score_done=r['score_done'],commit=r['commit'],commit_wave=r['commit_wave'],ready_to_score_us=(r['score_start']-r['ready'])/1e6,score_to_commit_us=(r['commit']-r['score_done'])/1e6)
     pages.append(z);sample_pages.append(z)
   for slot,pgs in props.items():
    for pg in pgs:proposal_requests.append(dict(run=run,B=B,mode=mode,query=144+slot,page=pg,**{k:v for k,v in req.get((slot,pg),{}).items() if k not in ('page','slot')},**flags[slot,pg]))
   meta.append(dict(run=run,B=B,mode=mode,queries=B,observed_io_gated_dispatch_pages=ngates,gpu_idle_us=gpu_idle/1e6,spec_pages=len(sample_pages)))
for name,data in [('ledger-proposals',proposal_requests),('ledger-pages',pages),('ledger-waves',waveout),('ledger-gates',gates),('ledger-summary',meta)]:
 (p/(name+'.json')).write_text(json.dumps(data,indent=2))
print('pages',len(pages),'waves',len(waveout),'io_gates',len(gates))
