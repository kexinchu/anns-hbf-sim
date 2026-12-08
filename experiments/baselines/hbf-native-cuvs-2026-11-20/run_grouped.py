import sys,json,ctypes as C
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as m
P=Path('/home/kec23008/hbf-native-cuvs-2026-11-20')
m.cl=m.bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');m.cl.set_carveout.argtypes=[C.c_int];m.cl.set_carveout(50)
jobs=[('cached_custom',-1,1024,0),('cuvs_whole_list',3,0,-1)]
for name,mode,chunk,selector in jobs:m.run_cut(1,False,direct_mode=mode,chunk=chunk,selector=selector)
rows=[]
for rep in range(12):
 for name,mode,chunk,selector in (jobs if rep%2==0 else jobs[::-1]):
  ans,r=m.run_cut(1,False,direct_mode=mode,chunk=chunk,selector=selector);r.update(name=name,rep=rep,**m.quality(ans,m.ref));rows.append(r)
  m.np.save(P/(name+'_answers.npy'),ans)
 P.joinpath('grouped_results.json').write_text(json.dumps(rows,indent=2));print(rep,[(r['name'],r['wall_ms']) for r in rows[-2:]],flush=True)
