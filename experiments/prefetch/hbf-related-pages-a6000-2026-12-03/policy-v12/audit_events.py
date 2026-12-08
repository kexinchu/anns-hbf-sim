import json,collections
from pathlib import Path
p=Path(__file__).resolve().parent
sel=json.loads((p/'FROZEN_SELECTION.json').read_text())['selected'];results=[]
for k in [0,1]+sel:
 rows=[json.loads(x) for x in (p/f'validation-r1-p{k}.jsonl').open()]
 bursts=[json.loads(x) for x in (p/f'validation-r1-p{k}-bursts.jsonl').open()]
 req={};remain={};merged={};completed={};busy=False;kind=None;outstanding=0;frames=0;peak=0;last=0;gpu=0;hbf=0;overlap=0;stages=collections.Counter()
 for line in (p/f'ledger-b8-q144-k{k}.jsonl').open():
  x=json.loads(line);t=x['t_ps'];ev=x['event'];s=x['slot'];i=x['id'];assert t>=last
  dt=t-last;gpu+=dt*busy;hbf+=dt*(outstanding>0);overlap+=dt*(busy and outstanding>0)
  if busy:stages[kind]+=dt
  last=t
  if ev in ('gpu_batch_start','control_batch_start'):
   assert not busy;busy=True;kind='control' if ev=='control_batch_start' else ('score' if x['page']==0 else 'merge')
  elif ev in ('gpu_batch_done','control_batch_done'):assert busy;busy=False
  elif ev=='wave_known':assert remain.get(s,0)==0;remain[s]=x['value'];merged[s]=False
  elif ev=='read_issue':
   assert i not in req;req[i]=[s,x['page'],0];outstanding+=1;frames+=1;peak=max(peak,frames);assert frames<=8192
  elif ev in ('read_done','frame_ready','score_start','score_done'):
   stage={'read_done':1,'frame_ready':2,'score_start':3,'score_done':4}[ev]
   assert req[i]==[s,x['page'],stage-1],(ev,i,req[i]);req[i][2]=stage
   if stage==1:outstanding-=1
   if stage==3:assert busy
   if stage==4:frames-=1;remain[s]-=1;assert remain[s]>=0
  elif ev=='merge_start':assert busy and remain[s]==0 and not merged[s]
  elif ev=='merge_done':assert remain[s]==0;merged[s]=True
  elif ev=='control_start':assert busy and (s not in remain or (remain[s]==0 and merged[s]))
  elif ev=='query_done':assert remain[s]==0 and merged[s];completed[s]=t
 assert len(completed)==8 and not busy and outstanding==frames==0
 assert all(r[2]==4 for r in req.values())
 b=bursts[0];assert b['k']==k and b['burst']==0
 assert (gpu,hbf,overlap,peak,len(req))==(b['GPU_busy_ps'],b['HBF_outstanding_ps'],b['overlap_ps'],b['peak_frames'],b['reads'])
 for r in rows[:8]:assert completed[r['query']-144]==r['latency_ps']
 results.append(dict(policy=k,queries=8,reads=len(req),peak_frames=peak,gpu_busy_ps=gpu,hbf_outstanding_ps=hbf,overlap_ps=overlap,gpu_resource_stages_ps=dict(stages),causality_and_conservation_pass=True))
(p/'event-audit.json').write_text(json.dumps(results,indent=2));print('PASS event ledgers',len(results))
