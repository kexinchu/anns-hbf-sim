import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
sel=C.CDLL(str(ROOT/'libselection_scalar.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
exec(s)
cl=libs['baseline'];rows=[]
jobs=[('baseline',-1),('scalar_cached_topk',0)]
for name,mode in jobs:
 ans,r=run_cut(1,False,selector=mode);quality(ans,ref);print('warm',name,r['wall_ms'],flush=True)
for rep in range(12):
 for name,mode in (jobs if rep%2==0 else jobs[::-1]):
  ans,r=run_cut(1,False,selector=mode);r.update(name=name,repeat=rep,**quality(ans,ref));rows.append(r);np.save(ROOT/('scalar_answers_'+name+'.npy'),ans)
 ROOT.joinpath('scalar_results.json').write_text(json.dumps(rows,indent=2));print('paired',rep,[(r['name'],r['wall_ms'],r['stages_ms']['local_top10']) for r in rows[-2:]],flush=True)
print('COMPLETE',flush=True)
