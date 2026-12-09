import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
sel=C.CDLL(str(ROOT/'libselection_scalar.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
libs['stripe4']=bind(ROOT/'libstripe4.so');exec(ROOT.joinpath('generated_refine.py').read_text())
table=json.loads(ROOT.joinpath('shape_calibration.json').read_text())['table'];opts=sorted(set(table));bucket={'opts':opts,'table':[opts.index(c) for c in table]}
jobs=[('baseline','baseline',-1,None),('topk_only','baseline',0,None),('bucket_only','stripe4',-1,bucket),('bucket_and_topk','stripe4',0,bucket)]
for name,ln,sm,b in jobs:
 cl=libs[ln];ans,r=run_cut(1,False,bucket=b,selector=sm);quality(ans,ref)
rows=[]
for rep in range(12):
 for name,ln,sm,b in (jobs if rep%2==0 else jobs[::-1]):
  cl=libs[ln];ans,r=run_cut(1,False,bucket=b,selector=sm);r.update(name=name,library=ln,repeat=rep,**quality(ans,ref));assert r['gpu_live_bytes']<32*1024**3;rows.append(r);np.save(ROOT/('accepted_answers_'+name+'.npy'),ans)
 ROOT.joinpath('final_results.json').write_text(json.dumps(dict(rows=rows,jobs=jobs,scope='Frozen actual shape LUT and scalar cached exact top10; alternating paired final repeats, B2048 same index, queries, FP32 and 32GiB memory budget'),indent=2));print('paired',rep,[(r['name'],round(r['wall_ms'],3)) for r in rows[-len(jobs):]],flush=True)
print('COMPLETE',flush=True)
