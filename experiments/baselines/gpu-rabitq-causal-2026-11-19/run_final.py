from pathlib import Path
import subprocess,os,json,random
p=Path('/home/kexin/gpu-rabitq-causal-20261119');os.chdir(p);(p/'results').mkdir(exist_ok=True)
# First collect attribution without using it for clean timing
for b in [32,128]:
 for label,extra in [('raw',{}),('pool',{'POOL':'1'}),('cached',{'POOL':'1','DEVICE_CACHE':'1'}),('cached_wave',{'POOL':'1','DEVICE_CACHE':'1','WAVE':'1'})]:
  env=os.environ.copy();env.update(extra,STAGES='1',LIMIT='128',OUT=f'results/stage_{b}_{label}')
  with open(f'stages_{b}_{label}.log','w') as f:subprocess.run(['bash','run.sh','./bench',str(b),'64','3'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  print('STAGES',b,label,flush=True)
rows=[];jobs=[(b,label,r) for b in [32,128] for label in ['raw','pool','cached','cached_wave'] for r in range(3)];random.Random(1924).shuffle(jobs)
for b,label,r in jobs:
 env=os.environ.copy();env['OUT']=f'results/{b}_{label}_{r}'
 for x in ['STAGES','PHASES','REPLAY','LIMIT','WAVE','POOL','DEVICE_CACHE']:env.pop(x,None)
 if label!='raw':env['POOL']='1'
 if label.startswith('cached'):env['DEVICE_CACHE']='1'
 if label.endswith('wave'):env['WAVE']='1'
 with open(f'results/{b}_{label}_{r}.log','w') as f:subprocess.run(['bash','run.sh','./bench',str(b),'64','5'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 a=[json.loads(x) for x in Path(f'results/{b}_{label}_{r}.log').read_text().splitlines() if x.startswith('{')]
 assert a and all(x['recall']>.95 and x['bad_ids']==0 for x in a)
 for x in a:x.update(variant=label,run=r);rows.append(x)
 Path('final_timings.json').write_text(json.dumps(rows,indent=2));print('TIMING',b,label,r,flush=True)
print('DONE',flush=True)
