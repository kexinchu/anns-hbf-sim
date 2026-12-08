from pathlib import Path
import json,numpy as np,hashlib
p=Path('/home/kexin/gpu-rabitq-feedback-20261119')
r=json.loads((p/'timings.json').read_text());a=[]
for b in [1,8,32,128]:
 base=np.median([x['ms'] for x in r if x['batch']==b and x['variant']=='original' and x['repeat']>=0])
 ref=np.sort(np.fromfile(p/f'results/b{b}_original_r0.ids',dtype='int64').reshape(-1,10),axis=1)
 for v in ['original','control','recheck','wave','both']:
  z=[x for x in r if x['batch']==b and x['variant']==v and x['repeat']>=0]
  means=[np.median([x['ms'] for x in z if x['run']==j]) for j in range(3)]
  matches=[]
  for j in range(3):
   ids=np.sort(np.fromfile(p/f'results/b{b}_{v}_r{j}.ids',dtype='int64').reshape(-1,10),axis=1);matches.append(float(np.mean(np.all(ids==ref,axis=1))))
  a.append(dict(batch=b,variant=v,median_ms=float(np.median([x['ms'] for x in z])),run_medians_ms=means,speedup_over_original=float(base/np.median([x['ms'] for x in z])),recall_min=min(x['recall'] for x in z),recall_max=max(x['recall'] for x in z),fraction_identical_query_sets=matches))
manifest={}
for f in [p/'index.bin',p/'bench_original',p/'bench',p/'queries.f32',p/'truth.u32']:
 h=hashlib.sha256()
 with f.open('rb') as z:
  while True:
   c=z.read(1024*1024)
   if not c:break
   h.update(c)
 manifest[f.name]=h.hexdigest()
summary=dict(timing=a,runs=60,timed_query_executions=60*5*448,source_commit='33d1de70fba2bd86390ea5915c62917c3a85c2ff',sha256=manifest)
(p/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
