from pathlib import Path
import json,os,random,subprocess,numpy as np
p=Path('/home/kexin/gpu-rabitq-feedback-20261119');os.chdir(p);jobs=[(b,v,r) for b in [8,32,128] for v in ['original','wave','recheck'] for r in range(3)];random.Random(1922).shuffle(jobs);rows=[]
for b,v,r in jobs:
 stem=f'results/clean_b{b}_{v}_r{r}';env=os.environ.copy();env['OUT']=stem
 for name in ['FB_TRACE','FB_MODE','FB_KERNEL_TIMING','LIMIT','CALIBRATE']:env.pop(name,None)
 with open(stem+'.log','w') as f:subprocess.run(['bash','run.sh','./bench_original' if v=='original' else './bench_clean_'+v,str(b),'64','7'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 a=[json.loads(x) for x in Path(stem+'.log').read_text().splitlines() if x.startswith('{')]
 assert a and all(x['bad_ids']==0 and x['recall']>.95 for x in a)
 for x in a:x.update(variant=v,run=r);rows.append(x)
 Path('clean_timings.json').write_text(json.dumps(rows,indent=2));print(stem,np.median([x['ms'] for x in a if x['repeat']>=0]),flush=True)
out=[]
for b in [8,32,128]:
 bas=np.median([x['ms'] for x in rows if x['batch']==b and x['variant']=='original' and x['repeat']>=0])
 ref=np.sort(np.fromfile(f'results/clean_b{b}_original_r0.ids',dtype='int64').reshape(-1,10),axis=1)
 for v in ['original','wave','recheck']:
  a=[x for x in rows if x['batch']==b and x['variant']==v and x['repeat']>=0];times=[x['ms'] for x in a]
  matches=[]
  for j in range(3):
   ids=np.sort(np.fromfile(f'results/clean_b{b}_{v}_r{j}.ids',dtype='int64').reshape(-1,10),axis=1);matches.append(float(np.mean(np.all(ids==ref,axis=1))))
  out.append(dict(batch=b,variant=v,median_ms=float(np.median(times)),run_medians_ms=[float(np.median([x['ms'] for x in a if x['run']==j])) for j in range(3)],speedup=float(bas/np.median(times)),recall_min=min(x['recall'] for x in a),recall_max=max(x['recall'] for x in a),same_result_sets=matches))
Path('clean_summary.json').write_text(json.dumps(out,indent=2));print('DONE',flush=True)
