from pathlib import Path
import json,numpy as np
p=Path('/home/kexin/gpu-rabitq-causal-20261119');out={}
for file in ['fine_stages32.log','pool_stages32.log','pool_wave_stages32.log','fine_stages128.log','pool_stages128.log','pool_wave_stages128.log']:
 f=p/file
 if not f.exists():continue
 pending=[];valid=[];walls=[]
 for l in f.read_text().splitlines():
  if l.startswith('STAGE '):
   _,name,gpu,cpu=l.split();pending.append((name,float(gpu),float(cpu)))
  elif l.startswith('{'):
   x=json.loads(l)
   if x['repeat']>=0:valid+=pending;walls.append(x['ms']/int(np.ceil(x['queries']/x['batch'])))
   pending=[]
 names=list(dict.fromkeys(x[0] for x in valid));d={n:dict(stream_ms=float(np.mean([x[1] for x in valid if x[0]==n])),host_ms=float(np.mean([x[2] for x in valid if x[0]==n]))) for n in names}
 out[file]=dict(stages=d,wall_ms_per_batch=float(np.mean(walls)),sum_stream_ms=sum(x['stream_ms'] for x in d.values()))
(p/'stage_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
