from pathlib import Path
import statistics as st
exec(Path('/home/kec23008/hbf-gemm-async-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
names.update({6:'async_prefetch_A_only',7:'async_prefetch_B_only'})
candidates=[]
for filename in ['family_results.json','refine_results.json','eight_results.json']:
 rr=json.loads(DEST.joinpath(filename).read_text())
 for family in dict.fromkeys(r['family'] for r in rr):
  base=st.mean(r['wall_ms'] for r in rr if r['family']==family and r['variant']==-1)
  for v in sorted({r['variant'] for r in rr if r['family']==family and r['variant']>=0}):
   mean=st.mean(r['wall_ms'] for r in rr if r['family']==family and r['variant']==v);candidates.append(dict(family=family,variant=v,wall_ms=mean,baseline_ms=base,ratio=mean/base))
best=min(candidates,key=lambda r:r['ratio']);DEST.joinpath('best_candidate.json').write_text(json.dumps(dict(best=best,all=candidates),indent=2));print('BEST',best,flush=True)
jobs=[('baseline','relaxed',-1),('simplified_sync','relaxed',1),('serialized_async','relaxed',3),('overlapped_async','relaxed',5),('best_candidate',best['family'],best['variant'])]
loaded={f:bind(DEST/('lib'+f+'.so')) for _,f,v in jobs}
for label,f,v in jobs:custom=loaded[f];measure(v,-1)
rows=[]
for rep in range(12):
 for label,f,v in (jobs if rep%2==0 else jobs[::-1]):
  custom=loaded[f];ans,r=measure(v,rep);r.update(job=label,family=f);rows.append(r);np.save(DEST/('accepted_check_'+label+'.npy'),ans)
 DEST.joinpath('final_results.json').write_text(json.dumps(dict(rows=rows,jobs=jobs),indent=2));print('paired',rep,[(r['job'],round(r['wall_ms'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
