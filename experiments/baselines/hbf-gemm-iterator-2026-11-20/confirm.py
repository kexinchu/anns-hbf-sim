from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-iterator-2026-11-20/run.py').read_text().split('for f in jobs:run(f,-1)')[0])
jobs=['baseline','countAB','countA','countB','activeAB']
for f in jobs[1:]:
 if f not in libs:
  z=bind(DEST/('lib'+f+'.so'));z.set_carveout.argtypes=[C.c_int];z.set_carveout(50);libs[f]=z
for f in jobs:run(f,-1)
rows=[]
for rep in range(30):
 for f in (jobs if rep%2==0 else jobs[::-1]):
  ans,r=run(f,rep);rows.append(r);np.save(DEST/('confirm_'+f+'_answers.npy'),ans)
 DEST.joinpath('confirm_results.json').write_text(json.dumps(rows,indent=2))
 print('paired',rep,[(r['job'],round(r['wall_ms'],3),round(r['stages_ms']['gemm'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
