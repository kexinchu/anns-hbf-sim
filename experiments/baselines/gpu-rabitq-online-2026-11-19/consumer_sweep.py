import os,subprocess,json,random,sys,statistics
from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119'); dataset=sys.argv[1];mode=sys.argv[2]
cwd=r if dataset=='deep' else Path('/data/gpu-rabitq-feedback-highdim')
e=os.environ.copy();e['POOL']='1';e['DEVICE_CACHE']='1';e['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
if dataset=='gist':e['HIGH_DIM']='1'
if mode=='calibrate':e['CALIBRATE']='1'
probes=int(sys.argv[3]);out=r/(dataset+'_consumer_'+mode);out.mkdir(exist_ok=True)
jobs=[(b,variant,t,rep) for rep in range(1 if mode=='calibrate' else 3) for b in [32,128] for variant,t in [('tile',0),('recheck',0),('recheck',512)]]
random.Random(392).shuffle(jobs)
for b,v,t,rep in jobs:
 name=f'p{probes}_b{b}_{v}_t{t}_r{rep}';env=e.copy();env['OUT']=str(out/name)
 if t:env['FEEDBACK_TILE']=str(t)
 with open(out/(name+'.jsonl'),'w') as f,open(out/(name+'.err'),'w') as err:
  result=subprocess.run([str(r/('bench_'+v)),str(b),str(probes),'3' if mode=='calibrate' else '7'],cwd=cwd,env=env,stdout=f,stderr=err)
 if result.returncode:raise RuntimeError((name,(out/(name+'.err')).read_text()[-2000:]))
 data=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines() if x.startswith('{')]
 print(name,'median',statistics.median(x['ms'] for x in data if x['repeat']>=0),'recall',data[-1]['recall'],flush=True)
