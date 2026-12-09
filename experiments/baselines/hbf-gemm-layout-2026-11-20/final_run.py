from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-layout-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
jobs=[('baseline','h8',-1),('compact','h8',4),('padded','g8',4),('transpose8','t2',1),('transpose16','t4',1)]
libs={f:bind(DEST/('lib'+f+'.so')) for _,f,_ in jobs}
rows=[]
for label,f,v in jobs:
 custom=libs[f];measure(v,-1)
for rep in range(12):
 for label,f,v in (jobs if rep%2==0 else jobs[::-1]):
  custom=libs[f];ans,r=measure(v,rep);r.update(job=label,family=f);rows.append(r)
  np.save(DEST/(label+'_answers.npy'),ans)
 DEST.joinpath('final_results.json').write_text(json.dumps(dict(jobs=jobs,rows=rows),indent=2))
 print('paired',rep,[(r['job'],round(r['wall_ms'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
