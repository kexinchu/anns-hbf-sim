from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-iterator-2026-11-20/experiment.py').read_text().rsplit("\nif __name__=='__main__':",1)[0])
jobs=['baseline','maskA','maskB','maskAB','countAB','boolAB'];libs={}
for f in jobs[1:]:
 z=bind(DEST/('lib'+f+'.so'));z.set_carveout.argtypes=[C.c_int];z.set_carveout(50);libs[f]=z
original=basecl
def run(f,rep):
 global basecl
 basecl=original if f=='baseline' else libs[f]
 ans,r=measure(-1,rep);r['job']=f
 assert r['set_agreement']==1.0 and r['gpu_live_bytes']==13476601856
 return ans,r
for f in jobs:run(f,-1)
rows=[]
for rep in range(12):
 for f in (jobs if rep%2==0 else jobs[::-1]):
  ans,r=run(f,rep);rows.append(r);np.save(DEST/(f+'_answers.npy'),ans)
 DEST.joinpath('results.json').write_text(json.dumps(rows,indent=2))
 print('paired',rep,[(r['job'],round(r['wall_ms'],3),round(r['stages_ms']['gemm'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
