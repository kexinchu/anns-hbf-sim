import json, statistics as st
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (p/'primary.jsonl').open()]
bursts=[json.loads(x) for x in (p/'primary-bursts.jsonl').open()]
assert len(rows)==200 and len(bursts)==25
summary=[]
for k in range(5):
 r=[x for x in rows if x['k']==k]; b=[x for x in bursts if x['k']==k]
 summary.append(dict(k=k,queries=len(r),mean_response_ms=st.mean(x['latency_ps'] for x in r)/1e9,mean_batch_completion_ms=st.mean(x['batch_end_ps'] for x in b)/1e9,recall=st.mean(x['recall'] for x in r),pages=st.mean(x['pages'] for x in r),rounds=st.mean(x['rounds'] for x in r),mean_gpu_busy_ms=st.mean(x['GPU_busy_ps'] for x in b)/1e9,mean_overlap_ms=st.mean(x['overlap_ps'] for x in b)/1e9))
(p/'summary.json').write_text(json.dumps(summary,indent=2))
# Independently audit the event ledger: request causality, conservation,
# GPU exclusivity, wave barriers, response completion, and overlap accounting.
req={}; remain={}; merged={}; completed={}; busy=False; outstanding=0; frames=0; peak=0; last=0; gpu=0; hbf=0; overlap=0
for line in (p/'ledger-b8-q80-k0.jsonl').open():
 x=json.loads(line);t=x['t_ps'];ev=x['event'];s=x['slot'];i=x['id'];assert t>=last
 dt=t-last;gpu+=dt*busy;hbf+=dt*(outstanding>0);overlap+=dt*(busy and outstanding>0);last=t
 if ev in ('gpu_batch_start','control_batch_start'): assert not busy;busy=True
 elif ev in ('gpu_batch_done','control_batch_done'): assert busy;busy=False
 elif ev=='wave_known':
  assert remain.get(s,0)==0;remain[s]=x['value'];merged[s]=False
 elif ev=='read_issue':
  assert i not in req;req[i]=[s,x['page'],0];outstanding+=1;frames+=1;peak=max(peak,frames);assert frames<=8192
 elif ev in ('read_done','frame_ready','score_start','score_done'):
  stage={'read_done':1,'frame_ready':2,'score_start':3,'score_done':4}[ev]
  assert req[i]==[s,x['page'],stage-1],(ev,i,req[i]);req[i][2]=stage
  if stage==1:outstanding-=1
  if stage==3:assert busy
  if stage==4:frames-=1;remain[s]-=1;assert remain[s]>=0
 elif ev=='merge_start': assert busy and remain[s]==0 and not merged[s]
 elif ev=='merge_done': assert remain[s]==0;merged[s]=True
 elif ev=='control_start': assert busy and (s not in remain or (remain[s]==0 and merged[s]))
 elif ev=='query_done': assert remain[s]==0 and merged[s];completed[s]=t
assert len(completed)==8 and not busy and outstanding==frames==0
assert all(r[2]==4 for r in req.values())
b=bursts[0];assert b['k']==0 and b['burst']==0
assert (gpu,hbf,overlap,peak,len(req))==(b['GPU_busy_ps'],b['HBF_outstanding_ps'],b['overlap_ps'],b['peak_frames'],b['reads'])
for r in rows[:8]:assert completed[r['query']-80]==r['latency_ps']
(p/'ledger-audit.json').write_text(json.dumps(dict(pass_all=True,queries=8,reads=len(req),peak_frames=peak,gpu_busy_ps=gpu,hbf_outstanding_ps=hbf,overlap_ps=overlap),indent=2))
print(json.dumps(summary,indent=2))
