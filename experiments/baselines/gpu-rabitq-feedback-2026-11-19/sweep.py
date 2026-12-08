from pathlib import Path
import os,subprocess,json,random,time
p=Path('/home/kexin/gpu-rabitq-feedback-20261119');os.chdir(p);(p/'results').mkdir(exist_ok=True)
meta=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,clocks.sm,clocks.mem,temperature.gpu','--format=csv'],text=True);(p/'gpu_before.txt').write_text(meta)
jobs=[(b,v,r) for b in [1,8,32,128] for v in ['original','control','recheck','wave','both'] for r in range(3)];random.Random(1911).shuffle(jobs); rows=[]
for b,v,r in jobs:
 stem=f'results/b{b}_{v}_r{r}';env=os.environ.copy();env['OUT']=stem;env['FB_MODE']=str(dict(original=0,control=0,recheck=1,wave=2,both=3)[v]);env.pop('FB_TRACE',None)
 cmd=['bash','run.sh','./bench_original' if v=='original' else './bench',str(b),'64','5'];st=time.time()
 with open(stem+'.log','w') as f:ret=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
 if ret.returncode:raise RuntimeError(stem)
 vals=[json.loads(x) for x in Path(stem+'.log').read_text().splitlines() if x.startswith('{')]
 if not vals or any(x['bad_ids'] or x['recall']<.94 for x in vals):raise RuntimeError('quality '+stem+' '+str(vals))
 for x in vals:x.update(variant=v,run=r);rows.append(x)
 (p/'timings.json').write_text(json.dumps(rows,indent=2));print(stem,'secs',round(time.time()-st,2),'recall',vals[-1]['recall'],flush=True)
(p/'gpu_after.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
print('TIMING_DONE',flush=True)
for b in [32,128]:
 for mode in [0,1,2]:
  stem=f'traces/b{b}_m{mode}';env=os.environ.copy();env.update(FB_TRACE=stem,FB_MODE=str(mode),LIMIT='128',OUT=stem)
  with open(stem+'.log','w') as f:subprocess.run(['bash','run.sh','./bench',str(b),'64','0'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  print('TRACE',stem,flush=True)
print('DONE',flush=True)
