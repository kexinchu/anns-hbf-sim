import os,subprocess,json,random,sys,time
from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119'); dataset=sys.argv[1]; mode=sys.argv[2]
cwd=r if dataset=='deep' else Path('/data/gpu-rabitq-feedback-highdim')
env=os.environ.copy();env['POOL']='1';env['DEVICE_CACHE']='1'
lib=Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia')
env['LD_LIBRARY_PATH']=':'.join(str(p) for p in lib.glob('*/lib'))+':'+env.get('LD_LIBRARY_PATH','')
if dataset=='gist':env['HIGH_DIM']='1'
out=r/(dataset+'_'+mode);out.mkdir(exist_ok=True)
if mode=='calibrate':
 env['CALIBRATE']='1';jobs=[(p,b,t,0) for p in ([64] if dataset=='deep' else [64,128,256]) for b in [32,128] for t in [0,128,256,512]];reps=3
else:
 cfg=json.loads((r/'selection.json').read_text())[dataset]
 jobs=[(cfg['probes'],b,t,j) for j in range(3) for b in [32,128] for t in [0,cfg['tile']]];reps=7
random.Random(101).shuffle(jobs)
for p,b,t,j in jobs:
 name=f'p{p}_b{b}_t{t}_r{j}';e=env.copy();e['OUT']=str(out/name)
 if t:e['FEEDBACK_TILE']=str(t)
 if (out/(name+'.jsonl')).exists():continue
 with open(out/(name+'.jsonl'),'w') as f,open(out/(name+'.err'),'w') as err:
  run=subprocess.run([str(r/'bench_tile'),str(b),str(p),str(reps)],cwd=cwd,env=e,stdout=f,stderr=err)
 if run.returncode:raise RuntimeError((name,run.returncode,(out/(name+'.err')).read_text()[-3000:]))
 data=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines() if x.startswith('{')]
 print(dataset,name,data[-1],flush=True)
