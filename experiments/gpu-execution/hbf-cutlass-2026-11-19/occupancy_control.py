from pathlib import Path
exec(Path('cublas_multiwarp.py').read_text().split('ref,_=functions')[0])
original_cl=cl
def bind(path):
 z=C.CDLL(path);z.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];return z
opt_cl=bind('./libcutlass_occupancy.so');cl=opt_cl;ref,_=run_mw(q,'cublas');tune=[]
for fuse in [False,True]:
 for cfg in range(len(configs)):
  ans,r=run_cut(cfg,fuse);quality(ans,ref);tt=[]
  for rep in range(2):_,r=run_cut(cfg,fuse);tt.append(r['wall_ms'])
  tune.append(dict(cfg=cfg,fuse=fuse,wall_ms=tt));print('tune',cfg,fuse,tt,flush=True)
best={f:min([r for r in tune if r['fuse']==f],key=lambda x:np.mean(x['wall_ms']))['cfg'] for f in [False,True]};print('best',best,flush=True);rows=[]
for refresh in [False,True]:
 for rep in range(3):
  jobs=['cublas','original_materialized','optimized_materialized','optimized_fused']
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas':ans,r=run_mw(q,'cublas',refresh)
   elif job=='original_materialized':cl=original_cl;ans,r=run_cut(1,False,False,refresh)
   else:cl=opt_cl;f=job=='optimized_fused';ans,r=run_cut(best[f],f,False,refresh)
   r.update(job=job,refresh=refresh,repeat=rep,**quality(ans,ref));rows.append(r);print(job,refresh,r['wall_ms'],flush=True)
  Path('occupancy_control.json').write_text(json.dumps(dict(rows=rows,tuning=tune,best=best,scope='CUTLASS launch bounds to128register ceiling and shared-memory carveout100, all other endpoint constraints preserved'),indent=2))
