from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-layout-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
jobs=[('baseline','t4',-1),('transpose16','t4',1),('fixed_shared_address','t4static',1),('prefetch_next','t4prefetch',1)]
libs={f:bind(DEST/('lib'+f+'.so')) for _,f,_ in jobs};rows=[]
for name,f,v in jobs:
 custom=libs[f];measure(v,-1)
for rep in range(12):
 for name,f,v in (jobs if rep%2==0 else jobs[::-1]):
  custom=libs[f];ans,r=measure(v,rep);r.update(job=name,family=f);rows.append(r)
  np.save(DEST/('prefetch_'+name+'_answers.npy'),ans)
 DEST.joinpath('prefetch_results.json').write_text(json.dumps(rows,indent=2))
 print('paired',rep,[(r['job'],round(r['wall_ms'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
