from pathlib import Path
import json,numpy as np
p=Path('/home/kexin/gpu-rabitq-causal-20261119');out={};times=json.loads((p/'final_timings.json').read_text());summary=[]
for b in [32,128]:
 for v in ['raw','pool','cached','cached_wave']:
  a=[x for x in times if x['batch']==b and x['variant']==v and x['repeat']>=0]
  summary.append(dict(batch=b,variant=v,ms448=float(np.median([x['ms'] for x in a])),run_medians=[float(np.median([x['ms'] for x in a if x['run']==j])) for j in range(3)],recall_min=min(x['recall'] for x in a),recall_max=max(x['recall'] for x in a)))
for f in p.glob('stages_*_*.log'):
 pending=[];valid=[];walls=[]
 for l in f.read_text().splitlines():
  if l.startswith('STAGE '):
   _,name,gpu,cpu=l.split();pending.append((name,float(gpu),float(cpu)))
  elif l.startswith('{'):
   x=json.loads(l)
   if x['repeat']>=0:valid+=pending;walls.append(x['ms']/int(np.ceil(x['queries']/x['batch'])))
   pending=[]
 names=list(dict.fromkeys(x[0] for x in valid));d={n:dict(stream_ms=float(np.mean([x[1] for x in valid if x[0]==n])),host_ms=float(np.mean([x[2] for x in valid if x[0]==n]))) for n in names}
 if d:out[f.name]=dict(stages=d,wall_ms_per_batch=float(np.mean(walls)),sum_stream_ms=sum(x['stream_ms'] for x in d.values()))
checks={}
for b in [32,128]:
 ref=np.sort(np.fromfile(p/f'results/{b}_raw_0.ids',dtype='int64').reshape(-1,10),axis=1)
 for v in ['pool','cached','cached_wave']:
  ids=np.sort(np.fromfile(p/f'results/{b}_{v}_0.ids',dtype='int64').reshape(-1,10),axis=1);checks[f'{b}_{v}']=float(np.mean(np.all(ids==ref,axis=1)))
res=dict(timing=summary,stages=out,output_set_match=checks);(p/'final_summary.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
